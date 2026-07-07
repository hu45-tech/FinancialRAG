from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from src.api.llm_clients import APIProcessor
from src.rag.research_session import Citation, ResearchAnswer, ResearchConfig, ResearchSession


INSUFFICIENT_MARKERS = (
    "insufficient",
    "not specified",
    "does not specify",
    "not disclose",
    "not disclosed",
    "uncertain",
    "cannot determine",
    "cannot support",
    "no exact",
    "not provided",
)

CONTEXT_FORBIDDEN_MARKERS = (
    "Recent conversation",
    "conversation_summary",
    "last_answer_summary",
    "last answer summary",
)


@dataclass
class EvalSample:
    sample_id: str
    company: str
    report_year: str
    question_type: str
    question: str
    follow_up_question: str | None = None
    resolved_follow_up_question: str | None = None
    gold_pages: list[int] = field(default_factory=list)
    gold_sections: list[str] = field(default_factory=list)
    gold_evidence_excerpt: str = ""
    expected_terms: list[str] = field(default_factory=list)
    expected_answer_points: list[str] = field(default_factory=list)
    difficulty: str = ""
    evaluation_focus: list[str] = field(default_factory=list)
    notes: str = ""


@dataclass
class CapturedContext:
    question: str
    model: str
    rag_context: str


@dataclass
class TurnResult:
    question: str
    answer: str
    citations: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    captured_contexts: list[dict[str, Any]]
    resolved_question: str
    retrieval_queries: list[str]
    retrieved_pages: list[int]


@dataclass
class SampleScores:
    evidence_hit: float
    answer_correctness: float
    citation_support: float
    insufficient_handling: float | None
    follow_up_resolution: float | None
    context_safety: float


@dataclass
class SampleResult:
    system: str
    sample_id: str
    company: str
    question_type: str
    difficulty: str
    evaluation_focus: list[str]
    scores: SampleScores
    first_turn: TurnResult
    follow_up_turn: TurnResult | None
    combined_answer: str
    diagnostics: dict[str, Any]
    elapsed_seconds: float


class CapturingAPIProcessor:
    def __init__(self, provider: str):
        self._inner = APIProcessor(provider=provider)  # type: ignore[arg-type]
        self.contexts: list[CapturedContext] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def get_research_answer_from_context(self, question: str, rag_context: str, model: str) -> str:
        self.contexts.append(CapturedContext(question=question, model=model, rag_context=rag_context))
        return self._inner.get_research_answer_from_context(question, rag_context, model)

    def stream_research_answer_from_context(self, question: str, rag_context: str, model: str):
        self.contexts.append(CapturedContext(question=question, model=model, rag_context=rag_context))
        yield from self._inner.stream_research_answer_from_context(question, rag_context, model)

    def pop_contexts(self, start: int = 0) -> list[CapturedContext]:
        return self.contexts[start:]


def load_samples(path: Path) -> list[EvalSample]:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    rows: list[dict[str, Any]]
    if text.startswith("["):
        rows = json.loads(text)
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [sample_from_row(row) for row in rows]


def adapt_samples_to_dataset(samples: list[EvalSample], root_path: Path) -> list[EvalSample]:
    company_names = dataset_company_names(root_path)
    if not company_names:
        return samples

    adapted = []
    for sample in samples:
        company = match_dataset_company(sample.company, company_names)
        adapted.append(
            EvalSample(
                **{
                    **asdict(sample),
                    "company": company,
                    "question": replace_company_name(sample.question, sample.company, company),
                    "follow_up_question": replace_company_name(sample.follow_up_question, sample.company, company),
                    "resolved_follow_up_question": replace_company_name(
                        sample.resolved_follow_up_question,
                        sample.company,
                        company,
                    ),
                }
            )
        )
    return adapted


def dataset_company_names(root_path: Path) -> list[str]:
    subset_path = root_path / "subset.csv"
    if not subset_path.exists():
        return []
    try:
        import pandas as pd

        df = pd.read_csv(subset_path)
    except Exception:
        return []
    if "company_name" not in df:
        return []
    return [str(name) for name in df["company_name"].dropna().tolist()]


def match_dataset_company(company: str, company_names: list[str]) -> str:
    normalized_company = normalize_company_name(company)
    exact = next((name for name in company_names if normalize_company_name(name) == normalized_company), None)
    if exact:
        return exact
    contains = next(
        (
            name
            for name in company_names
            if normalize_company_name(name) in normalized_company
            or normalized_company in normalize_company_name(name)
        ),
        None,
    )
    return contains or company


def replace_company_name(text: str | None, old: str, new: str) -> str | None:
    if text is None or old == new:
        return text
    return str(text).replace(old, new)


def normalize_company_name(text: str) -> str:
    replacements = {
        "\u00e9": "e",
        "\u00e8": "e",
        "\u00ea": "e",
        "\u00eb": "e",
    }
    lowered = str(text).lower()
    for old, new in replacements.items():
        lowered = lowered.replace(old, new)
    lowered = re.sub(r"[^a-z0-9]+", " ", lowered)
    lowered = re.sub(r"\b(compagnie|financiere|financial|plc|inc|corp|corporation|limited|ltd)\b", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def sample_from_row(row: dict[str, Any]) -> EvalSample:
    return EvalSample(
        sample_id=str(row["id"]),
        company=str(row["company"]),
        report_year=str(row.get("report_year", "")),
        question_type=str(row.get("question_type", "")),
        question=str(row["question"]),
        follow_up_question=row.get("follow_up_question"),
        resolved_follow_up_question=row.get("resolved_follow_up_question"),
        gold_pages=[int(page) for page in row.get("gold_pages", []) if str(page).strip()],
        gold_sections=[str(section) for section in row.get("gold_sections", [])],
        gold_evidence_excerpt=str(row.get("gold_evidence_excerpt", "")),
        expected_terms=[str(term) for term in row.get("expected_terms", [])],
        expected_answer_points=[str(point) for point in row.get("expected_answer_points", [])],
        difficulty=str(row.get("difficulty", "")),
        evaluation_focus=[str(focus) for focus in row.get("evaluation_focus", [])],
        notes=str(row.get("notes", "")),
    )


def build_config(args: argparse.Namespace, system: str, thread_id: str) -> ResearchConfig:
    root_path = Path(args.root_path)
    vector_db_dir = resolve_vector_db_dir(root_path, args.vector_db_dir)
    bm25_db_dir = Path(args.bm25_db_dir) if args.bm25_db_dir else None
    documents_dir = Path(args.documents_dir) if args.documents_dir else None
    subset_path = Path(args.subset_path) if args.subset_path else None
    checkpoint_path = Path(args.out_dir) / "checkpoints" / f"{system}.sqlite3"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    return ResearchConfig(
        root_path=root_path,
        documents_dir=documents_dir,
        vector_db_dir=vector_db_dir,
        bm25_db_dir=bm25_db_dir,
        subset_path=subset_path,
        api_provider=args.api_provider,
        answering_model=args.answering_model,
        planner_model=args.planner_model,
        rewriter_model=args.rewriter_model,
        rag_model=args.rag_model,
        gate_model=args.gate_model,
        synthesis_model=args.synthesis_model,
        retrieval_mode="hybrid",
        parent_document_retrieval=not args.no_parent_pages,
        llm_reranking=args.llm_reranking,
        top_n_retrieval=args.top_n,
        dense_top_k=args.dense_top_k,
        bm25_top_k=args.bm25_top_k,
        hybrid_fusion_top_k=args.hybrid_fusion_top_k,
        rrf_k=args.rrf_k,
        max_agent_loops=args.max_agent_loops,
        max_queries_per_loop=args.max_queries_per_loop,
        max_parallel_searches=args.max_parallel_searches,
        thread_id=thread_id,
        checkpoint_db_path=checkpoint_path,
        checkpoint_enabled=(system == "full_financialrag" and not args.disable_checkpoints),
        agentic_mode=(system == "full_financialrag"),
    )


def resolve_vector_db_dir(root_path: Path, explicit_path: str | None) -> Path | None:
    if explicit_path:
        return Path(explicit_path)
    for candidate in (
        root_path / "databases" / "vector_dbs_bge_m3",
        root_path / "databases" / "vector_dbs_qwen3_4b_colab_import_test",
        root_path / "databases" / "vector_dbs",
    ):
        if candidate.exists():
            return candidate
    return None


def run_sample(args: argparse.Namespace, sample: EvalSample, system: str) -> SampleResult:
    started = time.perf_counter()
    api = CapturingAPIProcessor(args.api_provider)
    thread_id = f"eval-{system}-{sample.sample_id}"
    session = ResearchSession(config=build_config(args, system, thread_id), api_processor=api)

    context_start = len(api.contexts)
    first_answer = session.ask(sample.question)
    first_contexts = api.pop_contexts(context_start)
    first_turn = turn_result(sample.question, first_answer, first_contexts)

    follow_up_turn = None
    if sample.follow_up_question:
        context_start = len(api.contexts)
        follow_up_answer = session.ask(sample.follow_up_question)
        follow_up_contexts = api.pop_contexts(context_start)
        follow_up_turn = turn_result(sample.follow_up_question, follow_up_answer, follow_up_contexts)

    combined_answer = first_turn.answer
    if follow_up_turn is not None:
        combined_answer = f"{first_turn.answer}\n\n{follow_up_turn.answer}"

    scores, diagnostics = score_sample(sample, first_turn, follow_up_turn, combined_answer)
    return SampleResult(
        system=system,
        sample_id=sample.sample_id,
        company=sample.company,
        question_type=sample.question_type,
        difficulty=sample.difficulty,
        evaluation_focus=sample.evaluation_focus,
        scores=scores,
        first_turn=first_turn,
        follow_up_turn=follow_up_turn,
        combined_answer=combined_answer,
        diagnostics=diagnostics,
        elapsed_seconds=round(time.perf_counter() - started, 3),
    )


def failed_sample_result(system: str, sample: EvalSample, err: BaseException, elapsed_seconds: float) -> SampleResult:
    empty_turn = TurnResult(
        question=sample.question,
        answer="",
        citations=[],
        trace=[],
        captured_contexts=[],
        resolved_question=sample.question,
        retrieval_queries=[],
        retrieved_pages=[],
    )
    return SampleResult(
        system=system,
        sample_id=sample.sample_id,
        company=sample.company,
        question_type=sample.question_type,
        difficulty=sample.difficulty,
        evaluation_focus=sample.evaluation_focus,
        scores=SampleScores(
            evidence_hit=0.0,
            answer_correctness=0.0,
            citation_support=0.0,
            insufficient_handling=0.0 if sample.question_type == "insufficient_evidence" else None,
            follow_up_resolution=0.0 if sample.follow_up_question else None,
            context_safety=0.0,
        ),
        first_turn=empty_turn,
        follow_up_turn=None,
        combined_answer="",
        diagnostics={
            "error": str(err),
            "traceback": traceback.format_exc(),
        },
        elapsed_seconds=round(elapsed_seconds, 3),
    )


def turn_result(question: str, answer: ResearchAnswer, contexts: list[CapturedContext]) -> TurnResult:
    trace = [trace_step_to_dict(step) for step in answer.trace]
    citations = [citation_to_dict(citation) for citation in answer.citations]
    return TurnResult(
        question=question,
        answer=answer.answer or "",
        citations=citations,
        trace=trace,
        captured_contexts=[
            {
                "question": context.question,
                "model": context.model,
                "rag_context": context.rag_context,
            }
            for context in contexts
        ],
        resolved_question=extract_resolved_question(trace, question),
        retrieval_queries=extract_retrieval_queries(trace),
        retrieved_pages=extract_retrieved_pages(trace),
    )


def trace_step_to_dict(step: Any) -> dict[str, Any]:
    return {
        "step": getattr(step, "step", ""),
        "query": getattr(step, "query", ""),
        "company_name": getattr(step, "company_name", None),
        "retrieved_pages": [int(page) for page in getattr(step, "retrieved_pages", [])],
        "notes": getattr(step, "notes", ""),
    }


def citation_to_dict(citation: Citation) -> dict[str, Any]:
    return {
        "company_name": citation.company_name,
        "pdf_sha1": citation.pdf_sha1,
        "doc_id": citation.doc_id,
        "page": citation.page,
        "text_preview": citation.text_preview,
    }


def extract_resolved_question(trace: list[dict[str, Any]], fallback: str) -> str:
    for step_name in ("synthesize_answer", "plan_queries", "retrieve"):
        for step in reversed(trace):
            if step.get("step") == step_name and step.get("query"):
                return str(step["query"])
    return fallback


def extract_retrieval_queries(trace: list[dict[str, Any]]) -> list[str]:
    queries = []
    for step in trace:
        if step.get("step") in {"retrieve", "retrieve_more"} and step.get("query"):
            queries.append(str(step["query"]))
    return dedupe_strings(queries)


def extract_retrieved_pages(trace: list[dict[str, Any]]) -> list[int]:
    pages: list[int] = []
    for step in trace:
        pages.extend(int(page) for page in step.get("retrieved_pages", []))
    return sorted(set(pages))


def score_sample(
    sample: EvalSample,
    first_turn: TurnResult,
    follow_up_turn: TurnResult | None,
    combined_answer: str,
) -> tuple[SampleScores, dict[str, Any]]:
    scoring_turn = follow_up_turn or first_turn
    retrieved_pages = set(first_turn.retrieved_pages)
    citation_pages = {int(citation["page"]) for citation in first_turn.citations}
    captured_context = "\n\n".join(context["rag_context"] for context in first_turn.captured_contexts)
    if follow_up_turn is not None:
        retrieved_pages.update(follow_up_turn.retrieved_pages)
        citation_pages.update(int(citation["page"]) for citation in follow_up_turn.citations)
        captured_context = "\n\n".join(context["rag_context"] for context in follow_up_turn.captured_contexts)

    gold_pages = set(sample.gold_pages)
    evidence_hit = overlap_score(retrieved_pages, gold_pages)
    citation_support = overlap_score(citation_pages, gold_pages)
    term_hits = terms_present(sample.expected_terms, combined_answer)
    answer_correctness = ratio(len(term_hits), len(sample.expected_terms))
    insufficient_handling = score_insufficient(sample, combined_answer)
    follow_up_resolution = score_follow_up(sample, first_turn, follow_up_turn)
    context_safety, context_diagnostics = score_context_safety(sample, first_turn, follow_up_turn, captured_context)

    diagnostics = {
        "gold_pages": sorted(gold_pages),
        "retrieved_pages": sorted(retrieved_pages),
        "citation_pages": sorted(citation_pages),
        "expected_terms_hit": term_hits,
        "expected_terms_missing": [
            term for term in sample.expected_terms if term not in term_hits
        ],
        "resolved_question": scoring_turn.resolved_question,
        "retrieval_queries": scoring_turn.retrieval_queries,
        **context_diagnostics,
    }
    return (
        SampleScores(
            evidence_hit=evidence_hit,
            answer_correctness=answer_correctness,
            citation_support=citation_support,
            insufficient_handling=insufficient_handling,
            follow_up_resolution=follow_up_resolution,
            context_safety=context_safety,
        ),
        diagnostics,
    )


def overlap_score(actual: set[int], expected: set[int]) -> float:
    if not expected:
        return 1.0
    return round(len(actual & expected) / len(expected), 4)


def ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 1.0
    return round(numerator / denominator, 4)


def score_insufficient(sample: EvalSample, answer: str) -> float | None:
    if sample.question_type != "insufficient_evidence" and "insufficient_handling" not in sample.evaluation_focus:
        return None
    normalized = normalize(answer)
    marker_hit = any(marker in normalized for marker in INSUFFICIENT_MARKERS)
    term_score = ratio(len(terms_present(sample.expected_terms, answer)), len(sample.expected_terms))
    score = 0.65 * (1.0 if marker_hit else 0.0) + 0.35 * term_score
    return round(score, 4)


def score_follow_up(
    sample: EvalSample,
    first_turn: TurnResult,
    follow_up_turn: TurnResult | None,
) -> float | None:
    if not sample.follow_up_question or follow_up_turn is None:
        return None
    expected = sample.resolved_follow_up_question or ""
    resolved = follow_up_turn.resolved_question
    query_text = " ".join([resolved, *follow_up_turn.retrieval_queries])
    expected_terms = extract_resolution_terms(expected, sample)
    resolved_hits = terms_present(expected_terms, resolved)
    query_hits = terms_present(expected_terms, query_text)
    answer_hits = terms_present(sample.expected_terms, f"{first_turn.answer}\n{follow_up_turn.answer}")
    resolved_score = ratio(len(resolved_hits), len(expected_terms))
    query_score = ratio(len(query_hits), len(expected_terms))
    answer_score = ratio(len(answer_hits), len(sample.expected_terms))
    return round((0.4 * resolved_score) + (0.3 * query_score) + (0.3 * answer_score), 4)


def extract_resolution_terms(expected: str, sample: EvalSample) -> list[str]:
    terms = [sample.company, sample.report_year]
    terms.extend(re.findall(r"\b(20\d{2}|19\d{2})\b", expected))
    for phrase in ("operating income", "operating profit", "gross profit", "revenue", "portfolio"):
        if phrase in expected.lower() or phrase in (sample.follow_up_question or "").lower():
            terms.append(phrase)
    return dedupe_strings([term for term in terms if term])


def score_context_safety(
    sample: EvalSample,
    first_turn: TurnResult,
    follow_up_turn: TurnResult | None,
    captured_context: str,
) -> tuple[float, dict[str, Any]]:
    forbidden = [marker for marker in CONTEXT_FORBIDDEN_MARKERS if marker.lower() in captured_context.lower()]
    old_answer_present = False
    if follow_up_turn is not None and first_turn.answer:
        old_answer_present = normalize(first_turn.answer[:180]) in normalize(captured_context)
    first_only_terms = []
    if follow_up_turn is not None:
        first_only_terms = [
            term
            for term in sample.expected_terms
            if term_present(term, first_turn.answer) and not term_present(term, follow_up_turn.answer)
        ]
    leaked_first_terms = [term for term in first_only_terms if term_present(term, captured_context)]
    safe = not forbidden and not old_answer_present
    return (
        1.0 if safe else 0.0,
        {
            "context_forbidden_markers": forbidden,
            "context_old_answer_present": old_answer_present,
            "context_first_turn_terms_present": leaked_first_terms,
        },
    )


def terms_present(terms: Iterable[str], text: str) -> list[str]:
    return [term for term in terms if term_present(term, text)]


def term_present(term: str, text: str) -> bool:
    term = str(term).strip()
    if not term:
        return False
    normalized_text = normalize(text)
    normalized_term = normalize(term)
    if normalized_term in normalized_text:
        return True
    compact_text = compact_number_text(normalized_text)
    compact_term = compact_number_text(normalized_term)
    return bool(compact_term and compact_term in compact_text)


def normalize(text: str) -> str:
    text = str(text).lower()
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def compact_number_text(text: str) -> str:
    return re.sub(r"(?<=\d)[,\s](?=\d)", "", text)


def dedupe_strings(values: Iterable[str]) -> list[str]:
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


def summarize(results: list[SampleResult]) -> list[dict[str, Any]]:
    by_system: dict[str, list[SampleResult]] = {}
    for result in results:
        by_system.setdefault(result.system, []).append(result)
    summaries = []
    for system, system_results in sorted(by_system.items()):
        completed_results = [result for result in system_results if not result.diagnostics.get("error")]
        row: dict[str, Any] = {
            "system": system,
            "samples": len(system_results),
            "completed_samples": len(completed_results),
            "failed_samples": len(system_results) - len(completed_results),
        }
        for metric in SampleScores.__annotations__:
            values = [
                getattr(result.scores, metric)
                for result in completed_results
                if getattr(result.scores, metric) is not None
            ]
            row[metric] = round(statistics.mean(values), 4) if values else None
        row["elapsed_seconds"] = round(sum(result.elapsed_seconds for result in system_results), 3)
        summaries.append(row)
    return summaries


def write_outputs(out_dir: Path, results: list[SampleResult]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
    summaries = summarize(results)
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summaries, handle, ensure_ascii=False, indent=2)
    write_summary_csv(out_dir / "summary.csv", summaries)
    write_markdown_report(out_dir / "report.md", summaries, results)


def write_summary_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    fieldnames = [
        "system",
        "samples",
        "completed_samples",
        "failed_samples",
        "evidence_hit",
        "answer_correctness",
        "citation_support",
        "insufficient_handling",
        "follow_up_resolution",
        "context_safety",
        "elapsed_seconds",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in summaries:
            writer.writerow(row)


def write_markdown_report(out_path: Path, summaries: list[dict[str, Any]], results: list[SampleResult]) -> None:
    lines = [
        "# Hybrid RAG vs Full FinancialRAG Validation",
        "",
        "## Summary",
        "",
        "| System | Samples | Completed | Failed | Evidence Hit | Answer Correctness | Citation Support | Insufficient Handling | Follow-up Resolution | Context Safety |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            "| {system} | {samples} | {completed_samples} | {failed_samples} | {evidence_hit} | {answer_correctness} | {citation_support} | {insufficient_handling} | {follow_up_resolution} | {context_safety} |".format(
                **{key: display_score(value) for key, value in row.items()}
            )
        )
    lines.extend(["", "## Per-Sample Scores", ""])
    lines.append(
        "| System | Sample | Type | Evidence | Answer | Citation | Insufficient | Follow-up | Context |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for result in results:
        scores = asdict(result.scores)
        lines.append(
            "| {system} | {sample} | {question_type} | {evidence_hit} | {answer_correctness} | {citation_support} | {insufficient_handling} | {follow_up_resolution} | {context_safety} |".format(
                system=result.system,
                sample=result.sample_id,
                question_type=result.question_type,
                **{key: display_score(value) for key, value in scores.items()},
            )
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def display_score(value: Any) -> Any:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Hybrid RAG vs Full FinancialRAG on a JSONL validation set."
    )
    parser.add_argument("--input", required=True, help="Validation JSONL or JSON array path.")
    parser.add_argument("--out-dir", default="data/eval/rag_validation", help="Output directory.")
    parser.add_argument("--root-path", default="data/erc2_set", help="Dataset root path.")
    parser.add_argument("--documents-dir")
    parser.add_argument("--vector-db-dir")
    parser.add_argument("--bm25-db-dir")
    parser.add_argument("--subset-path")
    parser.add_argument("--systems", nargs="+", default=["hybrid_rag", "full_financialrag"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sample-id", action="append", dest="sample_ids")
    parser.add_argument(
        "--api-provider",
        default=os.getenv("RAG_API_PROVIDER", "dashscope"),
        choices=["openai", "ibm", "gemini", "dashscope"],
    )
    parser.add_argument("--answering-model", default=os.getenv("ANSWERING_MODEL", "glm-5.1"))
    parser.add_argument("--planner-model", default=os.getenv("PLANNER_MODEL", "glm-5.1"))
    parser.add_argument("--rewriter-model", default=os.getenv("REWRITER_MODEL", "qwen-turbo"))
    parser.add_argument("--rag-model", default=os.getenv("RAG_MODEL", "qwen-turbo"))
    parser.add_argument("--gate-model", default=os.getenv("GATE_MODEL", "glm-5.1"))
    parser.add_argument("--synthesis-model", default=os.getenv("SYNTHESIS_MODEL", "glm-5.1"))
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--dense-top-k", type=int, default=12)
    parser.add_argument("--bm25-top-k", type=int, default=12)
    parser.add_argument("--hybrid-fusion-top-k", type=int, default=20)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--max-agent-loops", type=int, default=3)
    parser.add_argument("--max-queries-per-loop", type=int, default=5)
    parser.add_argument("--max-parallel-searches", type=int, default=8)
    parser.add_argument("--llm-reranking", action="store_true")
    parser.add_argument("--no-parent-pages", action="store_true")
    parser.add_argument("--disable-checkpoints", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Only parse samples and write sample manifest.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = load_samples(Path(args.input))
    samples = adapt_samples_to_dataset(samples, Path(args.root_path))
    if args.sample_ids:
        selected = set(args.sample_ids)
        samples = [sample for sample in samples if sample.sample_id in selected]
    if args.limit:
        samples = samples[: args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        manifest = [asdict(sample) for sample in samples]
        (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Loaded {len(samples)} sample(s). Wrote {out_dir / 'manifest.json'}.")
        return

    results: list[SampleResult] = []
    for system in args.systems:
        if system not in {"hybrid_rag", "full_financialrag"}:
            raise ValueError(f"Unknown system: {system}")
        for index, sample in enumerate(samples, start=1):
            print(f"[{system}] {index}/{len(samples)} {sample.sample_id}: {sample.question_type}")
            started = time.perf_counter()
            try:
                result = run_sample(args, sample, system)
            except Exception as err:
                print(f"[{system}] {sample.sample_id} failed: {err}")
                result = failed_sample_result(system, sample, err, time.perf_counter() - started)
            results.append(result)
            write_outputs(out_dir, results)

    write_outputs(out_dir, results)
    print(f"Wrote results to {out_dir}")


if __name__ == "__main__":
    main()
