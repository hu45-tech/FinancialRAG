from __future__ import annotations

import concurrent.futures
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Literal, Optional

import pandas as pd
from dotenv import load_dotenv

from src.rag.retrieval import HybridRetriever, VectorRetriever
from src.rag.retrieval_types import PublicRetrievalResult

if TYPE_CHECKING:
    from src.api.llm_clients import APIProcessor


RetrievalMode = Literal["vector", "hybrid"]
_TEST_CHECKPOINTERS: dict[str, Any] = {}

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def _env_value(name: str, default: str) -> str:
    return os.getenv(name, default).strip() or default


@dataclass
class ResearchConfig:
    root_path: Path = field(default_factory=Path.cwd)
    documents_dir: Optional[Path] = None
    vector_db_dir: Optional[Path] = None
    bm25_db_dir: Optional[Path] = None
    subset_path: Optional[Path] = None
    api_provider: Literal["openai", "ibm", "gemini", "dashscope"] = field(
        default_factory=lambda: _env_value("RAG_API_PROVIDER", "dashscope")  # type: ignore[return-value]
    )
    answering_model: str = field(default_factory=lambda: _env_value("ANSWERING_MODEL", "glm-5.1"))
    retrieval_mode: RetrievalMode = "hybrid"
    parent_document_retrieval: bool = True
    llm_reranking: bool = True
    top_n_retrieval: int = 10
    dense_top_k: int = 12
    bm25_top_k: int = 12
    hybrid_fusion_top_k: int = 20
    rrf_k: int = 60
    llm_reranking_sample_size: int = 30
    parallel_requests: int = 4
    full_context: bool = False
    max_history_turns: int = 8
    memory_turn_window: int = 5
    memory_company_window: int = 3
    memory_year_window: int = 4
    memory_metric_window: int = 6
    memory_evidence_ref_window: int = 12
    evidence_memory_turn_window: int = 5
    max_evidence_records: int = 40
    max_evidence_per_slot: int = 6
    max_evidence_total: int = 40
    agentic_mode: bool = True
    max_agent_loops: int = 3
    max_queries_per_loop: int = 5
    max_parallel_searches: int = 8
    planner_model: str = field(default_factory=lambda: _env_value("PLANNER_MODEL", "glm-5.1"))
    rewriter_model: str = field(default_factory=lambda: _env_value("REWRITER_MODEL", "qwen-turbo"))
    rag_model: str = field(default_factory=lambda: _env_value("RAG_MODEL", "qwen-turbo"))
    gate_model: str = field(default_factory=lambda: _env_value("GATE_MODEL", "glm-5.1"))
    synthesis_model: str = field(default_factory=lambda: _env_value("SYNTHESIS_MODEL", "glm-5.1"))
    thread_id: Optional[str] = None
    checkpoint_db_path: Optional[Path] = None
    checkpoint_enabled: bool = True

    def __post_init__(self):
        if self.api_provider not in {"openai", "ibm", "gemini", "dashscope"}:
            raise ValueError("RAG_API_PROVIDER must be one of: openai, ibm, gemini, dashscope")
        self.root_path = Path(self.root_path)
        databases_path = self.root_path / "databases"
        self.documents_dir = Path(self.documents_dir) if self.documents_dir else databases_path / "chunked_reports"
        self.vector_db_dir = Path(self.vector_db_dir) if self.vector_db_dir else databases_path / "vector_dbs"
        self.bm25_db_dir = Path(self.bm25_db_dir) if self.bm25_db_dir else databases_path / "bm25_dbs"
        self.subset_path = Path(self.subset_path) if self.subset_path else self.root_path / "subset.csv"
        self.checkpoint_db_path = (
            Path(self.checkpoint_db_path)
            if self.checkpoint_db_path
            else self.root_path / "runtime" / "langgraph_checkpoints.sqlite3"
        )


@dataclass
class Citation:
    company_name: str
    pdf_sha1: str
    doc_id: str
    page: int
    text_preview: str


@dataclass
class ResearchStep:
    step: str
    query: str
    company_name: Optional[str] = None
    retrieved_pages: list[int] = field(default_factory=list)
    notes: str = ""


@dataclass
class ResearchAnswer:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    companies: list[str] = field(default_factory=list)
    trace: list[ResearchStep] = field(default_factory=list)
    follow_up_context: dict[str, Any] = field(default_factory=dict)


@dataclass
class ResolvedResearchIntent:
    resolved_question: str
    intent_type: Literal["lookup", "compare", "explain", "expand_metric", "change_year", "clarify"]
    companies: list[str] = field(default_factory=list)
    years: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    needs_retrieval: bool = True
    answer_style: str = "concise"
    notes: str = ""


@dataclass
class ResearchQuery:
    company_name: str
    query: str
    purpose: str
    reuse_allowed: bool = True


@dataclass
class EvidenceRecord:
    company_name: str
    query: str
    result: PublicRetrievalResult
    citation: Citation
    turn_index: int
    years: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    slot_ids: list[str] = field(default_factory=list)
    source: str = ""
    score: float = 0.0


@dataclass
class ConversationTurn:
    user_message: str
    resolved_question: str
    answer: str
    companies: list[str]
    citations: list[Citation]
    trace: list[ResearchStep]


@dataclass
class ResearchState:
    companies: list[str] = field(default_factory=list)
    years: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    comparison_companies: list[str] = field(default_factory=list)
    last_resolved_question: str = ""
    last_answer_summary: str = ""


@dataclass
class _CompanyResearch:
    company_name: str
    question: str
    answer: str
    retrieval_results: list[PublicRetrievalResult]
    citations: list[Citation]
    trace: list[ResearchStep]


class ResearchSession:
    def __init__(
        self,
        config: Optional[ResearchConfig] = None,
        api_processor: Optional["APIProcessor"] = None,
        vector_retriever: Optional[VectorRetriever] = None,
        hybrid_retriever: Optional[HybridRetriever] = None,
    ):
        self.config = config or ResearchConfig()
        if api_processor is None:
            from src.api.llm_clients import APIProcessor

            api_processor = APIProcessor(provider=self.config.api_provider)
        self.api_processor = api_processor
        self._vector_retriever = vector_retriever
        self._hybrid_retriever = hybrid_retriever
        self._companies_df = self._load_companies()
        self.state = ResearchState()
        self.turns: list[ConversationTurn] = []
        self.evidence_memory: list[EvidenceRecord] = []
        self.thread_id = self.config.thread_id or str(uuid.uuid4())
        self.checkpointer = self._build_checkpointer()

    def ask(self, question: str) -> ResearchAnswer:
        question = question.strip()
        if not question:
            return ResearchAnswer(answer="Please provide a research question.")

        if self.config.agentic_mode:
            from src.agentic_rag import AgenticResearchGraph

            return AgenticResearchGraph(self).run(question)

        intent = self._resolve_turn_intent(question)
        trace = [
            ResearchStep(
                step="resolve_intent",
                query=question,
                retrieved_pages=[],
                notes=intent.notes,
            )
        ]

        if intent.intent_type == "clarify" or not intent.companies:
            answer = (
                "I need a company name or enough prior research context to continue. "
                "Please mention the company or clarify the research target."
            )
            research_answer = ResearchAnswer(
                answer=answer,
                companies=intent.companies,
                trace=trace,
                follow_up_context=self._current_follow_up_context(),
            )
            self._record_turn(question, intent, research_answer)
            return research_answer

        queries = self._plan_queries(intent)
        trace.append(
            ResearchStep(
                step="plan_queries",
                query=intent.resolved_question,
                retrieved_pages=[],
                notes=f"Planned {len(queries)} research queries for {len(intent.companies)} companies.",
            )
        )

        reused_evidence = self._select_reusable_evidence(intent)
        if reused_evidence:
            trace.append(
                ResearchStep(
                    step="reuse_evidence",
                    query=intent.resolved_question,
                    retrieved_pages=sorted({record.citation.page for record in reused_evidence}),
                    notes=f"Reused {len(reused_evidence)} evidence records from previous turns.",
                )
            )

        new_evidence = []
        if intent.needs_retrieval or not reused_evidence:
            company_results = self._run_research_queries(queries, intent)
            for result in company_results:
                trace.extend(result.trace)
                new_evidence.extend(
                    self._remember_evidence(
                        query=result.question,
                        retrieval_results=result.retrieval_results,
                        citations=result.citations,
                        intent=intent,
                    )
                )
        else:
            trace.append(
                ResearchStep(
                    step="retrieve_more",
                    query=intent.resolved_question,
                    retrieved_pages=[],
                    notes="Skipped retrieval because prior evidence was sufficient for this turn.",
                )
            )

        selected_evidence = self._dedupe_evidence([*reused_evidence, *new_evidence])
        citations = self._dedupe_citations(record.citation for record in selected_evidence)
        answer = self._synthesize_answer_from_evidence(intent, selected_evidence)
        trace.append(
            ResearchStep(
                step="synthesize_answer",
                query=intent.resolved_question,
                retrieved_pages=sorted({citation.page for citation in citations}),
                notes="Synthesized the answer from selected evidence and conversation state.",
            )
        )

        research_answer = ResearchAnswer(
            answer=answer,
            citations=citations,
            companies=intent.companies,
            trace=trace,
            follow_up_context={},
        )
        self._update_research_state(intent, research_answer)
        trace.append(
            ResearchStep(
                step="update_state",
                query=intent.resolved_question,
                retrieved_pages=[],
                notes="Updated conversation state and evidence memory.",
            )
        )
        research_answer.follow_up_context = self._current_follow_up_context()
        self._record_turn(question, intent, research_answer)
        return research_answer

    def ask_stream(self, question: str) -> Iterator[dict[str, Any]]:
        question = question.strip()
        if not question:
            answer = ResearchAnswer(answer="Please provide a research question.")
            yield {"event": "delta", "text": answer.answer}
            yield {"event": "done", "payload": answer}
            return

        if self.config.agentic_mode:
            from src.agentic_rag import AgenticResearchGraph

            yield from AgenticResearchGraph(self).stream(question)
            return

        yield {"event": "status", "message": "Analyzing question..."}
        intent = self._resolve_turn_intent(question)
        trace = [
            ResearchStep(
                step="resolve_intent",
                query=question,
                retrieved_pages=[],
                notes=intent.notes,
            )
        ]

        if intent.intent_type == "clarify" or not intent.companies:
            answer_text = (
                "I need a company name or enough prior research context to continue. "
                "Please mention the company or clarify the research target."
            )
            research_answer = ResearchAnswer(
                answer=answer_text,
                companies=intent.companies,
                trace=trace,
                follow_up_context=self._current_follow_up_context(),
            )
            self._record_turn(question, intent, research_answer)
            yield {"event": "delta", "text": answer_text}
            yield {"event": "done", "payload": research_answer}
            return

        yield {"event": "status", "message": "Planning retrieval..."}
        queries = self._plan_queries(intent)
        trace.append(
            ResearchStep(
                step="plan_queries",
                query=intent.resolved_question,
                retrieved_pages=[],
                notes=f"Planned {len(queries)} research queries for {len(intent.companies)} companies.",
            )
        )

        reused_evidence = self._select_reusable_evidence(intent)
        if reused_evidence:
            trace.append(
                ResearchStep(
                    step="reuse_evidence",
                    query=intent.resolved_question,
                    retrieved_pages=sorted({record.citation.page for record in reused_evidence}),
                    notes=f"Reused {len(reused_evidence)} evidence records from previous turns.",
                )
            )

        new_evidence = []
        if intent.needs_retrieval or not reused_evidence:
            yield {"event": "status", "message": "Retrieving evidence..."}
            company_results = self._run_research_queries(queries, intent)
            for result in company_results:
                trace.extend(result.trace)
                new_evidence.extend(
                    self._remember_evidence(
                        query=result.question,
                        retrieval_results=result.retrieval_results,
                        citations=result.citations,
                        intent=intent,
                    )
                )
        else:
            trace.append(
                ResearchStep(
                    step="retrieve_more",
                    query=intent.resolved_question,
                    retrieved_pages=[],
                    notes="Skipped retrieval because prior evidence was sufficient for this turn.",
                )
            )

        selected_evidence = self._dedupe_evidence([*reused_evidence, *new_evidence])
        citations = self._dedupe_citations(record.citation for record in selected_evidence)

        yield {"event": "status", "message": "Generating answer..."}
        answer_parts = []
        for delta in self._stream_synthesize_answer_from_evidence(intent, selected_evidence):
            answer_parts.append(delta)
            yield {"event": "delta", "text": delta}

        answer = "".join(answer_parts)
        trace.append(
            ResearchStep(
                step="synthesize_answer",
                query=intent.resolved_question,
                retrieved_pages=sorted({citation.page for citation in citations}),
                notes="Synthesized the answer from selected evidence and conversation state.",
            )
        )
        research_answer = ResearchAnswer(
            answer=answer,
            citations=citations,
            companies=intent.companies,
            trace=trace,
            follow_up_context={},
        )
        self._update_research_state(intent, research_answer)
        trace.append(
            ResearchStep(
                step="update_state",
                query=intent.resolved_question,
                retrieved_pages=[],
                notes="Updated conversation state and evidence memory.",
            )
        )
        research_answer.follow_up_context = self._current_follow_up_context()
        self._record_turn(question, intent, research_answer)
        yield {"event": "done", "payload": research_answer}

    def checkpoint_config(self) -> dict[str, Any]:
        return {
            "configurable": {
                "thread_id": self.thread_id,
                "checkpoint_ns": "",
            }
        }

    def load_checkpoint_research_memory(self) -> Any:
        if self.checkpointer is None:
            return None
        checkpoint = self.checkpointer.get_tuple(self.checkpoint_config())
        if checkpoint is None:
            return None
        values = checkpoint.checkpoint.get("channel_values", {})
        root = values.get("__root__", values)
        if not isinstance(root, dict):
            return None
        if root.get("research_memory") is not None:
            return self._coerce_research_memory(root["research_memory"])
        state = root.get("state")
        if state is None:
            return None
        memory = getattr(state, "research_memory", None)
        if memory is None and isinstance(state, dict):
            memory = state.get("research_memory")
        return self._coerce_research_memory(memory)

    def _build_checkpointer(self) -> Any:
        if not self.config.checkpoint_enabled:
            return None
        if self._allow_in_memory_checkpointer():
            from langgraph.checkpoint.memory import InMemorySaver

            key = str(self.config.checkpoint_db_path)
            if key not in _TEST_CHECKPOINTERS:
                _TEST_CHECKPOINTERS[key] = InMemorySaver()
            return _TEST_CHECKPOINTERS[key]

        try:
            from langgraph.checkpoint.sqlite import SqliteSaver
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "SQLite checkpointing is enabled, but langgraph-checkpoint-sqlite is not installed. "
                "Install langgraph-checkpoint-sqlite or set checkpoint_enabled=False for this session."
            ) from exc

        checkpoint_path = self.config.checkpoint_db_path
        if checkpoint_path is None:
            raise RuntimeError("checkpoint_db_path must be configured when checkpointing is enabled.")
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(SqliteSaver, "from_conn_string"):
            saver = SqliteSaver.from_conn_string(str(checkpoint_path))
            if hasattr(saver, "__enter__"):
                self._checkpoint_context = saver
                return saver.__enter__()
            return saver

        import sqlite3

        return SqliteSaver(sqlite3.connect(str(checkpoint_path), check_same_thread=False))

    def _allow_in_memory_checkpointer(self) -> bool:
        return bool(os.environ.get("PYTEST_CURRENT_TEST"))

    def _current_research_memory(
        self,
        missing_slots: list[str],
        weak_slots: list[str],
        fallback_intent: Any = None,
    ) -> Any:
        from src.agentic_rag.state import ResearchMemory

        intent = fallback_intent
        companies = getattr(intent, "companies", None) or self.state.companies
        years = getattr(intent, "years", None) or self.state.years
        metrics = getattr(intent, "metrics", None) or self.state.metrics
        return ResearchMemory(
            focused_companies=list(companies),
            years=list(years),
            metrics=list(metrics),
            last_question_type=str(getattr(intent, "intent_type", "")),
            last_resolved_question=(
                str(getattr(intent, "resolved_question", ""))
                or self.state.last_resolved_question
            ),
            last_answer_summary=self.state.last_answer_summary,
            recent_evidence_refs=self._recent_evidence_refs(),
            missing_slots=list(missing_slots),
            weak_slots=list(weak_slots),
        )

    def _coerce_research_memory(self, value: Any) -> Any:
        if value is None:
            return None
        from src.agentic_rag.state import ResearchMemory

        if isinstance(value, ResearchMemory):
            return value
        if isinstance(value, dict):
            allowed = ResearchMemory.__dataclass_fields__.keys()
            return ResearchMemory(**{key: value.get(key) for key in allowed if key in value})
        return None

    def _recent_evidence_refs(self, limit: Optional[int] = None) -> list[dict[str, Any]]:
        limit = self._positive_limit(limit if limit is not None else self.config.memory_evidence_ref_window)
        if limit == 0:
            return []
        refs = []
        seen = set()
        for record in reversed(self.evidence_memory):
            slot_ids = record.slot_ids or ["__unslotted__"]
            for slot_id in slot_ids:
                evidence_id = self._evidence_id(record, slot_id)
                if evidence_id in seen:
                    continue
                seen.add(evidence_id)
                refs.append(
                    {
                        "evidence_id": evidence_id,
                        "slot_id": slot_id,
                        "company_name": record.company_name,
                        "doc_id": record.citation.doc_id,
                        "page": record.citation.page,
                        "query": record.query,
                        "years": record.years,
                        "metrics": record.metrics,
                        "source": record.source,
                        "score": record.score,
                    }
                )
                if len(refs) >= limit:
                    return refs
        return refs

    def _resolve_turn_intent(self, message: str) -> ResolvedResearchIntent:
        try:
            if hasattr(self.api_processor, "resolve_research_intent"):
                raw_intent = self.api_processor.resolve_research_intent(
                    message=message,
                    state=asdict(self.state),
                    conversation=self._conversation_summary(),
                    known_companies=self._known_companies(),
                    model=self.config.planner_model or self.config.answering_model,
                )
                return self._coerce_intent(raw_intent, message)
        except Exception:
            pass
        return self._fallback_intent(message)

    def _coerce_intent(self, raw_intent: dict[str, Any], message: str) -> ResolvedResearchIntent:
        fallback = self._fallback_intent(message)
        companies = self._normalize_companies(raw_intent.get("companies") or fallback.companies)
        if not companies and fallback.companies:
            companies = fallback.companies
        years = self._dedupe_strings([*(raw_intent.get("years") or []), *([] if raw_intent.get("years") else fallback.years)])
        metrics = self._dedupe_strings([*(raw_intent.get("metrics") or []), *([] if raw_intent.get("metrics") else fallback.metrics)])
        intent_type = raw_intent.get("intent_type") or fallback.intent_type
        if intent_type not in {"lookup", "compare", "explain", "expand_metric", "change_year", "clarify"}:
            intent_type = fallback.intent_type
        resolved_question = raw_intent.get("resolved_question") or fallback.resolved_question
        needs_retrieval = bool(raw_intent.get("needs_retrieval", fallback.needs_retrieval))
        notes = raw_intent.get("notes") or fallback.notes
        if intent_type == "clarify" and companies:
            intent_type = fallback.intent_type
            resolved_question = fallback.resolved_question
            needs_retrieval = fallback.needs_retrieval
            notes = f"{notes} Recovered follow-up target from session state."
        return ResolvedResearchIntent(
            resolved_question=resolved_question,
            intent_type=intent_type,
            companies=companies,
            years=years,
            metrics=metrics,
            needs_retrieval=needs_retrieval,
            answer_style=raw_intent.get("answer_style") or fallback.answer_style,
            notes=notes,
        )

    def _fallback_intent(self, message: str) -> ResolvedResearchIntent:
        explicit_companies = self._extract_companies(message)
        companies = explicit_companies or self.state.companies.copy()
        years = self._extract_years(message) or self.state.years.copy()
        metrics = self._extract_metrics(message) or self.state.metrics.copy()
        intent_type = self._classify_intent(message, explicit_companies, years, metrics)

        if not companies:
            return ResolvedResearchIntent(
                resolved_question=message,
                intent_type="clarify",
                companies=[],
                years=years,
                metrics=metrics,
                needs_retrieval=False,
                answer_style="clarify",
                notes="No company found in the latest message or research state.",
            )

        resolved_question = self._build_resolved_question(message, companies, years, metrics)
        needs_retrieval = self._fallback_needs_retrieval(intent_type, explicit_companies, years, metrics)
        return ResolvedResearchIntent(
            resolved_question=resolved_question,
            intent_type=intent_type,
            companies=companies,
            years=years,
            metrics=metrics,
            needs_retrieval=needs_retrieval,
            answer_style="explain" if intent_type == "explain" else "compare" if intent_type == "compare" else "concise",
            notes="Resolved with rule-based conversation fallback.",
        )

    def _plan_queries(self, intent: ResolvedResearchIntent) -> list[ResearchQuery]:
        if len(intent.companies) <= 1:
            return [
                ResearchQuery(
                    company_name=intent.companies[0],
                    query=intent.resolved_question,
                    purpose=intent.intent_type,
                    reuse_allowed=intent.intent_type != "explain",
                )
            ]

        rephrased_questions = self._rephrase_multi_company_query(intent)
        return [
            ResearchQuery(
                company_name=company,
                query=rephrased_questions.get(company) or intent.resolved_question,
                purpose=intent.intent_type,
                reuse_allowed=intent.intent_type != "explain",
            )
            for company in intent.companies
        ]

    def _rephrase_multi_company_query(self, intent: ResolvedResearchIntent) -> dict[str, str]:
        try:
            return self.api_processor.get_rephrased_questions(intent.resolved_question, intent.companies)
        except Exception:
            return {company: f"{intent.resolved_question} Focus on {company}." for company in intent.companies}

    def _select_reusable_evidence(self, intent: ResolvedResearchIntent) -> list[EvidenceRecord]:
        if intent.intent_type in {"change_year", "expand_metric"}:
            return []
        if intent.needs_retrieval and intent.intent_type == "explain":
            return self._matching_evidence(intent)
        if intent.needs_retrieval:
            return []
        return self._matching_evidence(intent)

    def _matching_evidence(self, intent: ResolvedResearchIntent) -> list[EvidenceRecord]:
        matches = []
        for record in reversed(self.evidence_memory):
            if record.company_name not in intent.companies:
                continue
            if intent.years and record.years and not set(intent.years).intersection(record.years):
                continue
            if intent.metrics and record.metrics and not set(intent.metrics).intersection(record.metrics):
                continue
            matches.append(record)
        return list(reversed(matches))

    def _run_research_queries(
        self,
        queries: list[ResearchQuery],
        intent: ResolvedResearchIntent,
    ) -> list[_CompanyResearch]:
        max_workers = max(1, min(self.config.parallel_requests, len(queries)))

        def research(query: ResearchQuery) -> _CompanyResearch:
            return self._research_company(query.company_name, query.query)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            return list(executor.map(research, queries))

    def _remember_evidence(
        self,
        query: str,
        retrieval_results: list[PublicRetrievalResult],
        citations: list[Citation],
        intent: ResolvedResearchIntent,
    ) -> list[EvidenceRecord]:
        records = []
        citations_by_key = {(citation.doc_id, citation.page): citation for citation in citations}
        for result in retrieval_results:
            key = (result.get("doc_id", ""), result["page"])
            citation = citations_by_key.get(key)
            if citation is None:
                continue
            record = EvidenceRecord(
                company_name=citation.company_name,
                query=query,
                result=result,
                citation=citation,
                turn_index=len(self.turns),
                years=intent.years.copy(),
                metrics=intent.metrics.copy(),
            )
            records.append(record)
            self.evidence_memory.append(record)

        self._prune_evidence_memory(intent)
        return records

    def _prune_evidence_memory(self, intent: Any = None) -> None:
        max_records = self._positive_limit(self.config.max_evidence_records)
        if max_records == 0:
            self.evidence_memory = []
            return
        if not self.evidence_memory:
            return

        deduped_by_key: dict[tuple[str, str, int, str], EvidenceRecord] = {}
        for record in self.evidence_memory:
            key = (record.company_name, record.citation.doc_id, record.citation.page, record.query)
            deduped_by_key[key] = record
        records = list(deduped_by_key.values())

        latest_turn = max((record.turn_index for record in records), default=0)
        turn_window = self._positive_limit(self.config.evidence_memory_turn_window)
        min_turn = latest_turn - turn_window + 1 if turn_window else latest_turn + 1
        context = self._evidence_prune_context(intent)

        scored = [(self._evidence_relevance_score(record, context, latest_turn), record) for record in records]
        candidates = [
            (score, record)
            for score, record in scored
            if record.turn_index >= min_turn or score >= 3.0
        ]
        if not candidates:
            candidates = scored

        selected = sorted(
            candidates,
            key=lambda item: (item[0], item[1].turn_index, item[1].score),
            reverse=True,
        )[:max_records]
        selected_keys = {
            (record.company_name, record.citation.doc_id, record.citation.page, record.query)
            for _, record in selected
        }
        self.evidence_memory = [
            record
            for record in records
            if (record.company_name, record.citation.doc_id, record.citation.page, record.query) in selected_keys
        ]

    def _evidence_prune_context(self, intent: Any = None) -> dict[str, set[str]]:
        return {
            "companies": set(getattr(intent, "companies", None) or self.state.companies),
            "years": set(getattr(intent, "years", None) or self.state.years),
            "metrics": set(getattr(intent, "metrics", None) or self.state.metrics),
            "slot_ids": set(getattr(intent, "slot_ids", None) or []),
        }

    def _evidence_relevance_score(
        self,
        record: EvidenceRecord,
        context: dict[str, set[str]],
        latest_turn: int,
    ) -> float:
        score = 0.0
        if context["companies"] and record.company_name in context["companies"]:
            score += 3.0
        if context["years"] and set(record.years).intersection(context["years"]):
            score += 2.0
        if context["metrics"] and set(record.metrics).intersection(context["metrics"]):
            score += 2.0
        if context["slot_ids"] and set(record.slot_ids).intersection(context["slot_ids"]):
            score += 1.0
        distance = max(0, latest_turn - record.turn_index)
        score += max(0.0, 1.0 - (distance * 0.1))
        return score

    @staticmethod
    def _evidence_id(record: EvidenceRecord, slot_id: str) -> str:
        return "|".join(
            [
                str(record.company_name),
                str(record.citation.doc_id),
                str(record.citation.page),
                str(slot_id),
            ]
        )

    @staticmethod
    def _positive_limit(value: int) -> int:
        return max(0, int(value))

    def _dedupe_evidence(self, records: list[EvidenceRecord]) -> list[EvidenceRecord]:
        deduped = []
        seen = set()
        for record in records:
            key = (record.company_name, record.citation.doc_id, record.citation.page)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(record)
        return deduped

    def _synthesize_answer_from_evidence(
        self,
        intent: ResolvedResearchIntent,
        evidence_records: list[EvidenceRecord],
    ) -> str:
        context = self._format_evidence_context(evidence_records)
        if self.turns:
            context = f"Recent conversation:\n{self._conversation_text()}\n\n---\n\nSelected evidence:\n{context}"
        return self.api_processor.get_research_answer_from_context(
            question=intent.resolved_question,
            rag_context=context,
            model=self.config.answering_model,
        )

    def _stream_synthesize_answer_from_evidence(
        self,
        intent: ResolvedResearchIntent,
        evidence_records: list[EvidenceRecord],
    ) -> Iterator[str]:
        context = self._format_evidence_context(evidence_records)
        if self.turns:
            context = f"Recent conversation:\n{self._conversation_text()}\n\n---\n\nSelected evidence:\n{context}"
        if hasattr(self.api_processor, "stream_research_answer_from_context"):
            yield from self.api_processor.stream_research_answer_from_context(
                question=intent.resolved_question,
                rag_context=context,
                model=self.config.answering_model,
            )
            return
        yield self.api_processor.get_research_answer_from_context(
            question=intent.resolved_question,
            rag_context=context,
            model=self.config.answering_model,
        )

    def _format_evidence_context(self, records: list[EvidenceRecord]) -> str:
        context_parts = []
        for record in records:
            context_parts.append(
                f'Company: {record.company_name}\n'
                f"Page: {record.citation.page}\n"
                f'Query: {record.query}\n'
                f'"""\n{record.result["text"]}\n"""'
            )
        return "\n\n---\n\n".join(context_parts)

    def _update_research_state(self, intent: ResolvedResearchIntent, answer: ResearchAnswer) -> None:
        self.state.companies = intent.companies.copy()
        self.state.years = intent.years.copy()
        self.state.metrics = intent.metrics.copy()
        self.state.comparison_companies = intent.companies.copy() if len(intent.companies) > 1 else []
        self.state.last_resolved_question = intent.resolved_question
        self.state.last_answer_summary = self._preview(answer.answer, limit=220)

    def _record_turn(self, user_message: str, intent: ResolvedResearchIntent, answer: ResearchAnswer) -> None:
        self.turns.append(
            ConversationTurn(
                user_message=user_message,
                resolved_question=intent.resolved_question,
                answer=answer.answer,
                companies=answer.companies,
                citations=answer.citations,
                trace=answer.trace,
            )
        )
        if len(self.turns) > self.config.max_history_turns:
            self.turns = self.turns[-self.config.max_history_turns :]

    def _research_companies_in_parallel(
        self,
        companies: list[str],
        rephrased_questions: dict[str, str],
        fallback_question: str,
    ) -> list[_CompanyResearch]:
        max_workers = max(1, min(self.config.parallel_requests, len(companies)))

        def research(company: str) -> _CompanyResearch:
            return self._research_company(
                company_name=company,
                question=rephrased_questions.get(company) or fallback_question,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            return list(executor.map(research, companies))

    def _research_company(self, company_name: str, question: str) -> _CompanyResearch:
        retrieval_results = self._retrieve(company_name=company_name, query=question)
        citations = self._citations_from_results(company_name, retrieval_results)
        context = self._format_context(company_name, retrieval_results)
        answer = self.api_processor.get_research_answer_from_context(
            question=question,
            rag_context=context,
            model=self.config.answering_model,
        )
        retrieved_pages = [result["page"] for result in retrieval_results]
        trace = [
            ResearchStep(
                step="retrieve",
                query=question,
                company_name=company_name,
                retrieved_pages=retrieved_pages,
                notes=f"Retrieved {len(retrieval_results)} context blocks.",
            ),
            ResearchStep(
                step="answer",
                query=question,
                company_name=company_name,
                retrieved_pages=retrieved_pages,
                notes="Generated a grounded research answer from retrieved context.",
            ),
        ]
        return _CompanyResearch(
            company_name=company_name,
            question=question,
            answer=answer,
            retrieval_results=retrieval_results,
            citations=citations,
            trace=trace,
        )

    def _retrieve(self, company_name: str, query: str) -> list[PublicRetrievalResult]:
        if self.config.full_context:
            return self._get_vector_retriever().retrieve_all(company_name)

        if self._use_hybrid_retrieval:
            return self._get_hybrid_retriever().retrieve_by_company_name(
                company_name=company_name,
                query=query,
                dense_top_k=self.config.dense_top_k,
                bm25_top_k=self.config.bm25_top_k,
                fusion_top_k=self.config.hybrid_fusion_top_k,
                rrf_k=self.config.rrf_k,
                top_n=self.config.top_n_retrieval,
                return_parent_pages=self.config.parent_document_retrieval,
                apply_llm_reranking=self.config.llm_reranking,
                llm_reranking_sample_size=self.config.llm_reranking_sample_size,
            )

        return self._get_vector_retriever().retrieve_by_company_name(
            company_name=company_name,
            query=query,
            top_n=self.config.top_n_retrieval,
            return_parent_pages=self.config.parent_document_retrieval,
        )

    @property
    def _use_hybrid_retrieval(self) -> bool:
        return self.config.retrieval_mode == "hybrid" or self.config.llm_reranking

    def _get_vector_retriever(self) -> VectorRetriever:
        if self._vector_retriever is None:
            self._vector_retriever = VectorRetriever(
                vector_db_dir=self.config.vector_db_dir,
                documents_dir=self.config.documents_dir,
            )
        return self._vector_retriever

    def _get_hybrid_retriever(self) -> HybridRetriever:
        if self._hybrid_retriever is None:
            self._hybrid_retriever = HybridRetriever(
                vector_db_dir=self.config.vector_db_dir,
                bm25_db_dir=self.config.bm25_db_dir,
                documents_dir=self.config.documents_dir,
            )
        return self._hybrid_retriever

    def _load_companies(self) -> Optional[pd.DataFrame]:
        if self.config.subset_path and self.config.subset_path.exists():
            return pd.read_csv(self.config.subset_path)
        return None

    def _extract_companies(self, question: str) -> list[str]:
        if self._companies_df is None or "company_name" not in self._companies_df:
            return re.findall(r'"([^"]*)"', question)

        found_companies = []
        question_without_matches = question
        company_names = sorted(self._companies_df["company_name"].dropna().unique(), key=len, reverse=True)

        for company in company_names:
            escaped_company = re.escape(company)
            pattern = rf"{escaped_company}(?:\W|$)"
            if re.search(pattern, question_without_matches, re.IGNORECASE):
                found_companies.append(company)
                question_without_matches = re.sub(pattern, "", question_without_matches, flags=re.IGNORECASE)

        return found_companies

    def _format_context(self, company_name: str, retrieval_results: list[PublicRetrievalResult]) -> str:
        context_parts = []
        for result in retrieval_results:
            page_number = result["page"]
            text = result["text"]
            context_parts.append(
                f'Company: {company_name}\nPage: {page_number}\n"""\n{text}\n"""'
            )
        return "\n\n---\n\n".join(context_parts)

    def _citations_from_results(
        self,
        company_name: str,
        retrieval_results: list[PublicRetrievalResult],
    ) -> list[Citation]:
        citations = []
        pdf_sha1 = self._pdf_sha1_for_company(company_name)
        seen = set()
        for result in retrieval_results:
            doc_id = result.get("doc_id", "")
            page = result["page"]
            key = (company_name, doc_id, page)
            if key in seen:
                continue
            seen.add(key)
            citations.append(
                Citation(
                    company_name=company_name,
                    pdf_sha1=pdf_sha1 or doc_id,
                    doc_id=doc_id,
                    page=page,
                    text_preview=self._preview(result["text"]),
                )
            )
        return citations

    def _pdf_sha1_for_company(self, company_name: str) -> str:
        if self._companies_df is None or "sha1" not in self._companies_df:
            return ""
        matching_rows = self._companies_df[self._companies_df["company_name"] == company_name]
        if matching_rows.empty:
            return ""
        return str(matching_rows.iloc[0]["sha1"])

    def _synthesize_multi_company_answer(
        self,
        question: str,
        company_results: list[_CompanyResearch],
    ) -> str:
        context_parts = []
        for result in company_results:
            citation_pages = ", ".join(str(citation.page) for citation in result.citations)
            context_parts.append(
                f"Company: {result.company_name}\n"
                f"Sub-question: {result.question}\n"
                f"Supporting pages: {citation_pages}\n"
                f"Finding:\n{result.answer}"
            )
        return self.api_processor.get_research_answer_from_context(
            question=question,
            rag_context="\n\n---\n\n".join(context_parts),
            model=self.config.answering_model,
        )

    def _dedupe_citations(self, citations) -> list[Citation]:
        deduped = []
        seen = set()
        for citation in citations:
            key = (citation.company_name, citation.doc_id, citation.page)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(citation)
        return deduped

    def _current_follow_up_context(self) -> dict[str, Any]:
        return asdict(self.state)

    def _conversation_summary(self, limit: Optional[int] = None) -> list[dict[str, Any]]:
        limit = self._positive_limit(limit if limit is not None else self.config.memory_turn_window)
        if limit == 0:
            return []
        return [
            {
                "user_message": turn.user_message,
                "resolved_question": turn.resolved_question,
                "answer": self._preview(turn.answer, limit=220),
                "companies": turn.companies,
                "citations": [
                    {
                        "company_name": citation.company_name,
                        "page": citation.page,
                        "pdf_sha1": citation.pdf_sha1,
                    }
                    for citation in turn.citations[:6]
                ],
            }
            for turn in self.turns[-limit:]
        ]

    def _conversation_text(self) -> str:
        lines = []
        for turn in self.turns[-3:]:
            lines.append(f"User: {turn.user_message}")
            lines.append(f"Resolved question: {turn.resolved_question}")
            lines.append(f"Assistant: {self._preview(turn.answer, limit=260)}")
        return "\n".join(lines)

    def _known_companies(self) -> list[str]:
        if self._companies_df is None or "company_name" not in self._companies_df:
            return []
        return [str(company) for company in self._companies_df["company_name"].dropna().unique()]

    def _normalize_companies(self, companies: list[str]) -> list[str]:
        if not companies:
            return []
        known_companies = self._known_companies()
        normalized = []
        for company in companies:
            match = next((known for known in known_companies if known.lower() == str(company).lower()), None)
            normalized.append(match or str(company))
        return self._dedupe_strings(normalized)

    def _extract_years(self, text: str) -> list[str]:
        return self._dedupe_strings(re.findall(r"\b(20\d{2}|19\d{2})\b", text))

    def _extract_metrics(self, text: str) -> list[str]:
        metric_patterns = {
            "revenue": r"\brevenues?\b|sales",
            "operating income": r"operating income|operating profit",
            "net income": r"net income|net profit",
            "margin": r"\bmargin\b|gross margin|operating margin|profit margin",
            "total assets": r"total assets|\bassets\b",
            "cash flow": r"cash flow|operating cash",
            "segment": r"\bsegment\b|business unit|division",
        }
        lowered = text.lower()
        metrics = [metric for metric, pattern in metric_patterns.items() if re.search(pattern, lowered)]
        if metrics:
            return metrics
        if re.search(r"why|reason|explain|driver|cause|difference", lowered):
            return []
        if re.search(r"summarize|summary|detail|brief|conclusion|recap", lowered):
            return []
        if len(text.split()) <= 8 and not self._extract_companies(text):
            cleaned = re.sub(r"\b(what|about|also|and|then)\b", "", text, flags=re.IGNORECASE)
            cleaned = re.sub(r"[?.,]", " ", cleaned)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            if cleaned and not self._extract_years(cleaned):
                return [cleaned]
        return []

    def _classify_intent(
        self,
        message: str,
        explicit_companies: list[str],
        years: list[str],
        metrics: list[str],
    ) -> str:
        lowered = message.lower()
        if any(word in lowered for word in ["why", "reason", "explain", "driver", "cause"]):
            return "explain"
        if any(word in lowered for word in ["compare", "vs", "versus", "higher", "lower"]):
            return "compare"
        if len(explicit_companies or self.state.companies) > 1:
            return "compare"
        if self.state.years and years and years != self.state.years:
            return "change_year"
        if self.state.metrics and metrics and metrics != self.state.metrics:
            return "expand_metric"
        return "lookup"

    def _build_resolved_question(
        self,
        message: str,
        companies: list[str],
        years: list[str],
        metrics: list[str],
    ) -> str:
        parts = [message.strip()]
        if companies and not any(company.lower() in message.lower() for company in companies):
            parts.append(f"Companies: {', '.join(companies)}.")
        if years and not any(year in message for year in years):
            parts.append(f"Years: {', '.join(years)}.")
        if metrics and not any(metric.lower() in message.lower() for metric in metrics):
            parts.append(f"Metrics/topics: {', '.join(metrics)}.")
        return " ".join(parts)

    def _fallback_needs_retrieval(
        self,
        intent_type: str,
        explicit_companies: list[str],
        years: list[str],
        metrics: list[str],
    ) -> bool:
        if intent_type in {"explain", "change_year", "expand_metric", "compare"}:
            return True
        if explicit_companies and explicit_companies != self.state.companies:
            return True
        if years and years != self.state.years:
            return True
        if metrics and metrics != self.state.metrics:
            return True
        return not bool(self.evidence_memory)

    @staticmethod
    def _dedupe_strings(values: list[str]) -> list[str]:
        deduped = []
        seen = set()
        for value in values:
            value = str(value).strip()
            key = value.lower()
            if not value or key in seen:
                continue
            seen.add(key)
            deduped.append(value)
        return deduped

    @staticmethod
    def _preview(text: str, limit: int = 280) -> str:
        normalized = re.sub(r"\s+", " ", text).strip()
        if len(normalized) <= limit:
            return normalized
        return normalized[: limit - 3].rstrip() + "..."
