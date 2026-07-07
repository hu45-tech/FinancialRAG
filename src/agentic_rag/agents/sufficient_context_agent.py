from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from src.agentic_rag.runtime import AgentRuntime
from src.agentic_rag.state import AgentState, EvidenceItem, EvidenceSlot, SufficiencyResult


class SufficientContextAgent:
    def __init__(self, runtime: AgentRuntime | Any):
        self.runtime = runtime if isinstance(runtime, AgentRuntime) else AgentRuntime(runtime)
        self.session = self.runtime.session

    def judge(self, state: AgentState) -> SufficiencyResult:
        if state.answer_mode == "clarify":
            return SufficiencyResult(is_sufficient=True, reason="The user needs clarification.")

        if state.answer_mode == "answer_from_memory":
            has_memory = bool(state.evidence_records or self.session.evidence_memory)
            return SufficiencyResult(
                is_sufficient=has_memory,
                filled_slots=[],
                missing_slots=[] if has_memory else ["memory_evidence"],
                reason="Answer can be synthesized from session memory." if has_memory else "No reusable evidence in memory.",
            )

        llm_result = self._judge_with_llm(state)
        if llm_result is not None:
            return llm_result
        return self._judge_with_rules(state)

    def _judge_with_llm(self, state: AgentState) -> SufficiencyResult | None:
        processor = getattr(self.session.api_processor, "processor", None)
        if processor is None or not hasattr(processor, "send_message"):
            return None
        try:
            payload = self._judge_payload(processor, state)
            filled = self._valid_slot_ids(payload.get("filled_slots", []), state)
            missing = self._valid_slot_ids(payload.get("missing_slots", []), state)
            if not missing:
                missing = [slot.id for slot in state.required_slots if slot.id not in set(filled)]
            return SufficiencyResult(
                is_sufficient=bool(payload.get("is_sufficient", False)) and not missing,
                filled_slots=filled,
                missing_slots=missing,
                weak_slots=self._valid_slot_ids(payload.get("weak_slots", []), state),
                next_queries=[str(query) for query in payload.get("next_queries", [])],
                reason=str(payload.get("reason", "")),
            )
        except Exception:
            return None

    def _judge_payload(self, processor: Any, state: AgentState) -> dict[str, Any]:
        class SufficiencySchema(BaseModel):
            is_sufficient: bool = Field(description="Whether all required evidence slots are supported.")
            filled_slots: list[str] = Field(default_factory=list)
            missing_slots: list[str] = Field(default_factory=list)
            weak_slots: list[str] = Field(default_factory=list)
            next_queries: list[str] = Field(default_factory=list)
            reason: str = ""

        system_content = """
You are the Sufficient Context Agent in an Agentic RAG system.
Do not answer the user's question. Check only whether the compact evidence ledger
supports every required evidence slot.

Rules:
- Mark a slot filled only when the evidence directly supports the slot.
- If a number, period, company, segment, or guidance value is required but absent, mark it missing.
- Suggest targeted follow-up search queries for missing slots.
- Return JSON only.
"""
        context = self.runtime.contexts.sca(state)
        human_content = json.dumps(
            self.runtime.contexts.to_payload(context),
            ensure_ascii=False,
            indent=2,
        )
        result = processor.send_message(
            model=self.runtime.model_for("gate"),
            temperature=0,
            system_content=system_content,
            human_content=human_content,
            is_structured=True,
            response_format=SufficiencySchema,
        )
        response_data = getattr(processor, "response_data", None)
        if response_data is not None:
            self.session.api_processor.response_data = response_data
        return result if isinstance(result, dict) else {}

    def _judge_with_rules(self, state: AgentState) -> SufficiencyResult:
        filled_slots = []
        missing_slots = []
        for slot in state.required_slots:
            if self._slot_is_filled(slot, state.evidence):
                filled_slots.append(slot.id)
            else:
                missing_slots.append(slot.id)

        return SufficiencyResult(
            is_sufficient=not missing_slots,
            filled_slots=filled_slots,
            missing_slots=missing_slots,
            next_queries=[self._next_query_for_slot(slot, state) for slot in state.required_slots if slot.id in missing_slots],
            reason=(
                "All required evidence slots have supporting context."
                if not missing_slots
                else f"Missing evidence for {len(missing_slots)} required slot(s)."
            ),
        )

    def _slot_is_filled(self, slot: EvidenceSlot, evidence: list[EvidenceItem]) -> bool:
        slot_terms = [term.lower() for term in slot.query_terms if term]
        for item in evidence:
            if slot.company_name and item.company_name != slot.company_name:
                continue
            text = str(item.result.get("text", "")).lower()
            if not slot_terms:
                return True
            if any(term in text for term in slot_terms):
                return True
        return False

    def _next_query_for_slot(self, slot: EvidenceSlot, state: AgentState) -> str:
        terms = [slot.description, state.resolved_question, *slot.query_terms]
        terms.extend(["annual report", "financial results", "outlook", "guidance"])
        return " ".join(self.session._dedupe_strings(terms))

    def _valid_slot_ids(self, values: list[Any], state: AgentState) -> list[str]:
        valid_ids = {slot.id for slot in state.required_slots}
        return [str(value) for value in values if str(value) in valid_ids]
