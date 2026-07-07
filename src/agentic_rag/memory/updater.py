from __future__ import annotations

from dataclasses import replace
from typing import Any

from src.agentic_rag.state import AgentState, ResearchMemory
from src.rag.research_session import ResearchAnswer


class MemoryUpdater:
    def __init__(self, session: Any):
        self.session = session

    def update(
        self,
        state: AgentState,
        answer: ResearchAnswer,
        selected_evidence: list[Any],
    ) -> ResearchMemory:
        previous = state.research_memory or ResearchMemory()
        refs = self._recent_evidence_refs(selected_evidence)
        intent = state.intent

        focused_companies = self._trim_recent(
            self._keep_valid(
                getattr(intent, "companies", None) or state.focused_companies,
                previous.focused_companies,
            ),
            self._config_limit("memory_company_window"),
        )
        years = self._trim_recent(
            self._keep_valid(
                getattr(intent, "years", None) or state.years,
                previous.years,
            ),
            self._config_limit("memory_year_window"),
        )
        metrics = self._trim_recent(
            self._keep_valid(
                getattr(intent, "metrics", None) or state.metrics,
                previous.metrics,
            ),
            self._config_limit("memory_metric_window"),
        )
        question_type = str(getattr(intent, "intent_type", "") or state.answer_mode or previous.last_question_type)
        resolved_question = (
            str(getattr(intent, "resolved_question", "") or state.resolved_question)
            or previous.last_resolved_question
        )
        answer_summary = previous.last_answer_summary
        if self._should_update_answer_summary(state, refs):
            answer_summary = self.session._preview(answer.answer, limit=220)

        return replace(
            previous,
            focused_companies=focused_companies,
            years=years,
            metrics=metrics,
            last_question_type=question_type,
            last_resolved_question=resolved_question,
            last_answer_summary=answer_summary,
            recent_evidence_refs=self._merge_and_trim_refs(refs, previous.recent_evidence_refs, state),
            missing_slots=state.sufficiency.missing_slots.copy(),
            weak_slots=state.sufficiency.weak_slots.copy(),
        )

    def _should_update_answer_summary(self, state: AgentState, refs: list[dict[str, Any]]) -> bool:
        if state.answer_mode == "clarify":
            return False
        if refs:
            return True
        return bool(state.is_sufficient and state.final_answer)

    def _recent_evidence_refs(self, selected_evidence: list[Any]) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []
        seen = set()
        for record in selected_evidence:
            slot_ids = list(getattr(record, "slot_ids", []) or ["__unslotted__"])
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
                        "years": list(getattr(record, "years", []) or []),
                        "metrics": list(getattr(record, "metrics", []) or []),
                        "source": getattr(record, "source", "") or str(record.result.get("retriever", "")),
                        "score": self._score(getattr(record, "score", 0.0)),
                    }
                )
        return refs

    def _evidence_id(self, record: Any, slot_id: str) -> str:
        return "|".join(
            [
                str(record.company_name),
                str(record.citation.doc_id),
                str(record.citation.page),
                str(slot_id),
            ]
        )

    @staticmethod
    def _keep_valid(current: list[str] | None, previous: list[str]) -> list[str]:
        return list(current) if current else previous.copy()

    def _merge_and_trim_refs(
        self,
        current_refs: list[dict[str, Any]],
        previous_refs: list[dict[str, Any]],
        state: AgentState,
    ) -> list[dict[str, Any]]:
        limit = self._config_limit("memory_evidence_ref_window")
        if limit == 0:
            return []

        context = {
            "companies": set(state.focused_companies),
            "years": set(state.years),
            "metrics": set(state.metrics),
            "slot_ids": {
                *state.sufficiency.missing_slots,
                *state.sufficiency.weak_slots,
                *(slot.id for slot in state.required_slots),
            },
        }
        merged: list[dict[str, Any]] = []
        seen = set()

        def append(ref: dict[str, Any]) -> None:
            key = self._ref_key(ref)
            if key in seen:
                return
            seen.add(key)
            merged.append(ref)

        for ref in current_refs:
            append(ref)

        previous_candidates = previous_refs
        if current_refs:
            previous_candidates = sorted(
                previous_refs,
                key=lambda ref: self._ref_relevance_score(ref, context),
                reverse=True,
            )
            previous_candidates = [
                ref for ref in previous_candidates if self._ref_relevance_score(ref, context) > 0
            ]

        for ref in previous_candidates:
            append(ref)
            if len(merged) >= limit:
                break
        return merged[:limit]

    @staticmethod
    def _trim_recent(values: list[str], limit: int) -> list[str]:
        if limit <= 0:
            return []
        deduped = []
        seen = set()
        for value in values:
            value = str(value).strip()
            key = value.lower()
            if not value or key in seen:
                continue
            seen.add(key)
            deduped.append(value)
        return deduped[:limit]

    def _config_limit(self, name: str) -> int:
        return max(0, int(getattr(self.session.config, name, 0)))

    @staticmethod
    def _ref_key(ref: dict[str, Any]) -> tuple[Any, ...]:
        if ref.get("evidence_id"):
            return ("evidence_id", ref["evidence_id"])
        return (
            ref.get("company_name"),
            ref.get("doc_id"),
            ref.get("page"),
            ref.get("slot_id") or tuple(ref.get("slot_ids", [])),
        )

    @staticmethod
    def _ref_relevance_score(ref: dict[str, Any], context: dict[str, set[str]]) -> float:
        score = 0.0
        if context["companies"] and ref.get("company_name") in context["companies"]:
            score += 3.0
        if context["years"] and set(ref.get("years") or []).intersection(context["years"]):
            score += 2.0
        if context["metrics"] and set(ref.get("metrics") or []).intersection(context["metrics"]):
            score += 2.0
        ref_slot_ids = {ref.get("slot_id"), *ref.get("slot_ids", [])}
        if context["slot_ids"] and ref_slot_ids.intersection(context["slot_ids"]):
            score += 1.0
        return score

    @staticmethod
    def _score(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0
