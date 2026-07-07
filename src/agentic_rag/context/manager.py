from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any

from src.agentic_rag.state import AgentState, ResearchMemory, SearchQuery


@dataclass
class PlannerContext:
    latest_user_question: str
    research_memory: ResearchMemory
    known_companies: list[str] = field(default_factory=list)
    recent_turn_summaries: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RewriterContext:
    resolved_question: str
    required_slots: list[dict[str, Any]] = field(default_factory=list)
    focused_companies: list[str] = field(default_factory=list)
    years: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    missing_slots: list[str] = field(default_factory=list)
    recent_evidence_refs: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RagContext:
    search_queries: list[dict[str, Any]] = field(default_factory=list)
    retrieval_mode: str = "vector"
    loop_count: int = 0
    missing_slots: list[str] = field(default_factory=list)
    corpus_hints: list[str] = field(default_factory=list)


@dataclass
class SCAContext:
    required_slots: list[dict[str, Any]] = field(default_factory=list)
    evidence_ledger: list[dict[str, Any]] = field(default_factory=list)
    loop_count: int = 0


@dataclass
class SynthesisContext:
    selected_evidence_ledger: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    sufficiency_audit_note: str = ""
    missing_slots: list[str] = field(default_factory=list)
    weak_slots: list[str] = field(default_factory=list)


class AgentContextManager:
    def __init__(self, session: Any):
        self.session = session

    def planner(self, latest_user_question: str) -> PlannerContext:
        memory = self.session.load_checkpoint_research_memory()
        if memory is None:
            memory = self.session._current_research_memory(
                missing_slots=[],
                weak_slots=[],
            )
        return PlannerContext(
            latest_user_question=latest_user_question,
            research_memory=memory,
            known_companies=self.session._known_companies(),
            recent_turn_summaries=self.session._conversation_summary(limit=self.session.config.memory_turn_window),
        )

    def rewriter(self, state: AgentState) -> RewriterContext:
        missing_slots = state.sufficiency.missing_slots or state.research_memory.missing_slots
        return RewriterContext(
            resolved_question=state.resolved_question,
            required_slots=[self._slot_context(slot) for slot in state.required_slots],
            focused_companies=state.focused_companies.copy(),
            years=state.years.copy(),
            metrics=state.metrics.copy(),
            missing_slots=missing_slots.copy(),
            recent_evidence_refs=state.research_memory.recent_evidence_refs.copy(),
        )

    def rag(
        self,
        state: AgentState,
        queries: list[SearchQuery],
        corpus_hints: list[str],
    ) -> RagContext:
        retrieval_modes = self._dedupe_strings([query.retrieval_mode for query in queries])
        return RagContext(
            search_queries=[self._query_context(query) for query in queries],
            retrieval_mode=retrieval_modes[0] if len(retrieval_modes) == 1 else "mixed",
            loop_count=state.loop_count,
            missing_slots=state.sufficiency.missing_slots.copy(),
            corpus_hints=corpus_hints.copy(),
        )

    def sca(self, state: AgentState) -> SCAContext:
        return SCAContext(
            required_slots=[self._slot_context(slot) for slot in state.required_slots],
            evidence_ledger=[
                self._evidence_item_context(item)
                for item in state.evidence[: self.session.config.max_evidence_total]
            ],
            loop_count=state.loop_count,
        )

    def synthesis(self, state: AgentState, selected_evidence: list[Any]) -> SynthesisContext:
        citations = self.session._dedupe_citations(record.citation for record in selected_evidence)
        return SynthesisContext(
            selected_evidence_ledger=[
                self._evidence_record_context(record) for record in selected_evidence
            ],
            citations=[self._citation_context(citation) for citation in citations],
            sufficiency_audit_note=self._sufficiency_audit_note(state),
            missing_slots=state.sufficiency.missing_slots.copy(),
            weak_slots=state.sufficiency.weak_slots.copy(),
        )

    def format_synthesis_context(self, context: SynthesisContext) -> str:
        evidence_records = []
        for item in context.selected_evidence_ledger:
            evidence_records.append(
                "Company: {company_name}\nPage: {page}\nQuery: {query}\n\"\"\"\n{text}\n\"\"\"".format(
                    company_name=item.get("company_name", ""),
                    page=item.get("page", ""),
                    query=item.get("query", ""),
                    text=item.get("text", ""),
                )
            )
        evidence_context = "\n\n---\n\n".join(evidence_records)
        if not evidence_context:
            evidence_context = "No supporting evidence was found in the current session."
        if context.sufficiency_audit_note:
            return f"{context.sufficiency_audit_note}\n\n---\n\nSelected evidence:\n{evidence_context}"
        return f"Selected evidence:\n{evidence_context}"

    def to_payload(self, context: Any) -> dict[str, Any]:
        if is_dataclass(context):
            return asdict(context)
        if isinstance(context, dict):
            return context
        raise TypeError(f"Unsupported context payload type: {type(context).__name__}")

    def _slot_context(self, slot: Any) -> dict[str, Any]:
        return {
            "id": slot.id,
            "description": slot.description,
            "company_name": slot.company_name,
            "query_terms": slot.query_terms,
            "required": slot.required,
        }

    def _query_context(self, query: SearchQuery) -> dict[str, Any]:
        return {
            "query_id": query.id or f"{query.company_name}:{query.query}",
            "company_name": query.company_name,
            "query": query.query,
            "retrieval_mode": query.retrieval_mode,
            "slot_ids": query.slot_ids,
            "reason": query.reason,
        }

    def _evidence_item_context(self, item: Any) -> dict[str, Any]:
        return {
            "company_name": item.company_name,
            "page": item.citation.page,
            "query": item.query,
            "text": self.session._preview(item.result.get("text", ""), limit=900),
        }

    def _evidence_record_context(self, record: Any) -> dict[str, Any]:
        return {
            "company_name": record.company_name,
            "doc_id": record.citation.doc_id,
            "page": record.citation.page,
            "query": record.query,
            "years": record.years,
            "metrics": record.metrics,
            "text": record.result.get("text", ""),
        }

    def _citation_context(self, citation: Any) -> dict[str, Any]:
        return {
            "company_name": citation.company_name,
            "pdf_sha1": citation.pdf_sha1,
            "doc_id": citation.doc_id,
            "page": citation.page,
            "text_preview": citation.text_preview,
        }

    def _sufficiency_audit_note(self, state: AgentState) -> str:
        if state.is_sufficient or not state.required_slots:
            return ""
        missing = ", ".join(state.sufficiency.missing_slots) or "unknown"
        weak = ", ".join(state.sufficiency.weak_slots) or "none"
        reason = state.sufficiency.reason or "The evidence audit found missing required information."
        return (
            "Evidence audit note:\n"
            f"- The evidence is incomplete after {state.loop_count} retrieval loop(s).\n"
            f"- Missing slots: {missing}.\n"
            f"- Weak slots: {weak}.\n"
            f"- Gate reason: {reason}.\n"
            "The answer must explicitly describe what is missing and avoid unsupported conclusions."
        )

    @staticmethod
    def _dedupe_strings(values: list[str]) -> list[str]:
        deduped = []
        seen = set()
        for value in values:
            if not value or value in seen:
                continue
            seen.add(value)
            deduped.append(value)
        return deduped
