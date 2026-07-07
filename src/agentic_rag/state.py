from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re
from typing import Any, Literal


AnswerMode = Literal["answer_from_memory", "retrieve_then_answer", "clarify"]
AgentEventName = Literal["plan", "rewrite", "tool", "gate", "delta", "done", "error", "status"]
RetrievalModeName = Literal["none", "vector", "hybrid", "full_context"]
CorpusName = Literal[
    "hybrid_retrieval",
    "dense_vector_chunks",
    "bm25_lexical_chunks",
    "parent_page_context",
    "document_scope_catalog",
]


@dataclass
class SubTask:
    id: str
    goal: str
    company_name: str | None = None


@dataclass
class EvidenceSlot:
    id: str
    description: str
    company_name: str | None = None
    query_terms: list[str] = field(default_factory=list)
    required: bool = True


@dataclass
class SearchQuery:
    query: str
    company_name: str
    slot_ids: list[str] = field(default_factory=list)
    retrieval_mode: RetrievalModeName = "vector"
    reason: str = ""
    id: str = ""


@dataclass
class EvidenceItem:
    slot_ids: list[str]
    company_name: str
    query: str
    result: dict[str, Any]
    citation: Any
    corpus: str = "dense_vector_chunks"
    score: float = 0.0


@dataclass
class MemoryContext:
    conversation_memory: list[dict[str, Any]] = field(default_factory=list)
    focused_companies: list[str] = field(default_factory=list)
    last_company: str | None = None
    last_metrics: list[str] = field(default_factory=list)
    last_years: list[str] = field(default_factory=list)
    last_answer_summary: str = ""
    evidence_memory: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ResearchMemory:
    focused_companies: list[str] = field(default_factory=list)
    years: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    last_question_type: str = ""
    last_resolved_question: str = ""
    last_answer_summary: str = ""
    recent_evidence_refs: list[dict[str, Any]] = field(default_factory=list)
    missing_slots: list[str] = field(default_factory=list)
    weak_slots: list[str] = field(default_factory=list)


@dataclass
class RetrievalStat:
    query: str
    company_name: str
    corpus: str
    status: Literal["ok", "skipped", "error"]
    hit_count: int = 0
    message: str = ""
    loop_count: int = 0


@dataclass
class SufficiencyResult:
    is_sufficient: bool
    filled_slots: list[str] = field(default_factory=list)
    missing_slots: list[str] = field(default_factory=list)
    weak_slots: list[str] = field(default_factory=list)
    next_queries: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class AgentState:
    user_question: str
    resolved_question: str = ""
    answer_mode: AnswerMode = "retrieve_then_answer"
    focused_companies: list[str] = field(default_factory=list)
    years: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    subtasks: list[SubTask] = field(default_factory=list)
    required_slots: list[EvidenceSlot] = field(default_factory=list)
    memory_context: MemoryContext = field(default_factory=MemoryContext)
    research_memory: ResearchMemory = field(default_factory=ResearchMemory)
    search_queries: list[SearchQuery] = field(default_factory=list)
    evidence: list[EvidenceItem] = field(default_factory=list)
    evidence_records: list[Any] = field(default_factory=list)
    retrieval_stats: list[RetrievalStat] = field(default_factory=list)
    sufficiency: SufficiencyResult = field(default_factory=lambda: SufficiencyResult(False))
    loop_count: int = 0
    is_sufficient: bool = False
    final_answer: str | None = None
    trace_steps: list[Any] = field(default_factory=list)
    intent: Any = None


def agent_event(event: AgentEventName, **payload: Any) -> dict[str, Any]:
    return {"event": event, **payload}


def evidence_reducer(
    existing: list[EvidenceItem],
    incoming: list[EvidenceItem],
    max_per_slot: int = 6,
    max_total: int = 40,
) -> list[EvidenceItem]:
    candidates = [item for item in [*existing, *incoming] if _is_useful_evidence(item)]
    best_by_key: dict[tuple[str, str, Any, str], EvidenceItem] = {}
    for item in candidates:
        key = _evidence_key(item)
        current = best_by_key.get(key)
        if current is None or _evidence_rank(item) > _evidence_rank(current):
            best_by_key[key] = item

    ranked = sorted(best_by_key.values(), key=_evidence_rank, reverse=True)
    selected: list[EvidenceItem] = []
    slot_counts: dict[str, int] = {}
    for item in ranked:
        slot_ids = item.slot_ids or ["__unslotted__"]
        if any(slot_counts.get(slot_id, 0) >= max_per_slot for slot_id in slot_ids):
            continue
        selected.append(item)
        for slot_id in slot_ids:
            slot_counts[slot_id] = slot_counts.get(slot_id, 0) + 1
        if len(selected) >= max_total:
            break
    return selected


def _evidence_key(item: EvidenceItem) -> tuple[str, str, Any, str]:
    text = str(item.result.get("text", ""))
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]
    return (
        item.company_name.lower(),
        str(item.result.get("doc_id", "")),
        item.result.get("page"),
        digest,
    )


def _is_useful_evidence(item: EvidenceItem) -> bool:
    text = re.sub(r"\s+", " ", str(item.result.get("text", ""))).strip()
    if len(text) < 24:
        return False
    if item.result.get("page") is None and not item.result.get("doc_id"):
        return False
    boilerplate = {
        "table of contents",
        "forward-looking statements",
        "safe harbor",
    }
    lowered = text.lower()
    if any(term in lowered for term in boilerplate) and len(text) < 220:
        return False
    return True


def _evidence_rank(item: EvidenceItem) -> tuple[float, int, int, float]:
    text = re.sub(r"\s+", " ", str(item.result.get("text", ""))).strip()
    score = item.score or _coerce_score(item.result.get("retrieval_score")) or _coerce_score(item.result.get("distance"))
    source_bonus = {
        "hybrid_retrieval": 0.09,
        "parent_page_context": 0.08,
        "dense_vector_chunks": 0.06,
        "bm25_lexical_chunks": 0.05,
        "document_scope_catalog": 0.02,
    }.get(item.corpus, 0.0)
    compactness = 1.0 / max(1, len(text))
    return (float(score) + source_bonus, len(set(item.slot_ids)), -len(text), compactness)


def _coerce_score(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
