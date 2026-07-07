from __future__ import annotations

import json
from typing import Any

from src.rag import prompts
from src.agentic_rag.runtime import AgentRuntime
from src.agentic_rag.state import AgentState, EvidenceSlot, MemoryContext, SubTask


SUMMARY_TERMS = {
    "summarize",
    "summary",
    "recap",
    "conclusion",
    "brief",
    "\u603b\u7ed3",
    "\u6982\u62ec",
    "\u56de\u987e",
}


class PlannerAgent:
    def __init__(self, runtime: AgentRuntime | Any):
        self.runtime = runtime if isinstance(runtime, AgentRuntime) else AgentRuntime(runtime)
        self.session = self.runtime.session

    def plan(self, question: str) -> AgentState:
        intent = self._resolve_intent(question)
        answer_mode = self._answer_mode(question, intent)
        subtasks = self._build_subtasks(intent)
        slots = self._build_slots(intent, subtasks, answer_mode)

        return AgentState(
            user_question=question,
            resolved_question=intent.resolved_question,
            answer_mode=answer_mode,
            focused_companies=intent.companies.copy(),
            years=intent.years.copy(),
            metrics=intent.metrics.copy(),
            subtasks=subtasks,
            required_slots=slots,
            memory_context=self._memory_context(intent),
            research_memory=self.session._current_research_memory(
                missing_slots=[],
                weak_slots=[],
                fallback_intent=intent,
            ),
            intent=intent,
        )

    def _resolve_intent(self, question: str) -> Any:
        processor = getattr(self.session.api_processor, "processor", None)
        if processor is not None and hasattr(processor, "send_message"):
            try:
                context = self.runtime.contexts.planner(question)
                raw_intent = processor.send_message(
                    model=self.runtime.model_for("planner"),
                    temperature=0,
                    system_content=prompts.ResearchIntentPrompt.system_prompt,
                    human_content=json.dumps(
                        self.runtime.contexts.to_payload(context),
                        ensure_ascii=False,
                        indent=2,
                    ),
                    is_structured=True,
                    response_format=prompts.ResearchIntentPrompt.IntentSchema,
                )
                response_data = getattr(processor, "response_data", None)
                if response_data is not None:
                    self.session.api_processor.response_data = response_data
                intent = self.session._coerce_intent(raw_intent, question)
                return self._complete_follow_up_from_memory(question, intent)
            except Exception:
                pass
        intent = self.session._resolve_turn_intent(question)
        return self._complete_follow_up_from_memory(question, intent)

    def _complete_follow_up_from_memory(self, question: str, intent: Any) -> Any:
        memory = self.session.load_checkpoint_research_memory()
        if memory is None:
            memory = self.session._current_research_memory(
                missing_slots=[],
                weak_slots=[],
            )

        explicit_companies = self.session._extract_companies(question)
        if explicit_companies:
            return intent

        explicit_metrics = self.session._extract_metrics(question)
        explicit_years = self.session._extract_years(question)
        if not self._looks_like_light_follow_up(question, explicit_metrics, explicit_years):
            return intent

        companies = intent.companies or memory.focused_companies
        years = intent.years or explicit_years or memory.years
        metrics = explicit_metrics or intent.metrics
        if not companies or not (metrics or years):
            return intent

        from src.rag.research_session import ResolvedResearchIntent

        resolved_question = self._memory_resolved_question(companies, years, metrics)
        notes = "Resolved lightweight follow-up from ResearchMemory."
        if getattr(intent, "notes", ""):
            notes = f"{intent.notes} {notes}"
        return ResolvedResearchIntent(
            resolved_question=resolved_question,
            intent_type="lookup",
            companies=companies.copy(),
            years=years.copy(),
            metrics=metrics.copy(),
            needs_retrieval=True,
            answer_style="concise",
            notes=notes,
        )

    def _looks_like_light_follow_up(
        self,
        question: str,
        explicit_metrics: list[str],
        explicit_years: list[str],
    ) -> bool:
        lowered = question.lower()
        follow_up_terms = ["what about", "how about", "also", "same", "too", "也", "呢"]
        if any(term in lowered for term in follow_up_terms):
            return True
        return bool(explicit_metrics or explicit_years) and len(question.split()) <= 8

    def _memory_resolved_question(
        self,
        companies: list[str],
        years: list[str],
        metrics: list[str],
    ) -> str:
        company_text = self._join_readable(companies)
        metric_text = ", ".join(metrics) if metrics else "the requested financial topic"
        year_text = f" in {self._join_readable(years)}" if years else ""
        verb = "Compare" if len(companies) > 1 else "Analyze"
        return f"{verb} {company_text} {metric_text}{year_text}."

    def _memory_context(self, intent: Any) -> MemoryContext:
        state = self.session.state
        evidence_preview = []
        for record in self.session.evidence_memory[-8:]:
            evidence_preview.append(
                {
                    "company_name": record.company_name,
                    "query": record.query,
                    "page": record.citation.page,
                    "years": record.years,
                    "metrics": record.metrics,
                    "text": self.session._preview(record.result.get("text", ""), limit=180),
                }
            )
        companies = intent.companies or state.companies
        return MemoryContext(
            conversation_memory=self.session._conversation_summary(),
            focused_companies=companies.copy(),
            last_company=companies[-1] if companies else None,
            last_metrics=(intent.metrics or state.metrics).copy(),
            last_years=(intent.years or state.years).copy(),
            last_answer_summary=state.last_answer_summary,
            evidence_memory=evidence_preview,
        )

    def _answer_mode(self, question: str, intent: Any) -> str:
        if intent.intent_type == "clarify" or not intent.companies:
            return "clarify"
        lowered = question.lower()
        if not intent.needs_retrieval and self.session.evidence_memory:
            return "answer_from_memory"
        if any(term in lowered for term in SUMMARY_TERMS) and self.session.evidence_memory:
            return "answer_from_memory"
        return "retrieve_then_answer"

    def _build_subtasks(self, intent: Any) -> list[SubTask]:
        if not intent.companies:
            return []

        metric_text = ", ".join(intent.metrics) if intent.metrics else "the requested financial topic"
        year_text = f" for {', '.join(intent.years)}" if intent.years else ""
        return [
            SubTask(
                id=f"task_{index + 1}",
                company_name=company,
                goal=f"Find evidence about {metric_text}{year_text} for {company}.",
            )
            for index, company in enumerate(intent.companies)
        ]

    def _build_slots(self, intent: Any, subtasks: list[SubTask], answer_mode: str) -> list[EvidenceSlot]:
        if answer_mode in {"clarify", "answer_from_memory"}:
            return []

        slots: list[EvidenceSlot] = []
        metrics = intent.metrics or ["requested topic"]
        for subtask in subtasks:
            for metric in metrics:
                terms = self._slot_terms(intent, metric)
                slots.append(
                    EvidenceSlot(
                        id=f"{subtask.id}_{self._slug(metric)}",
                        company_name=subtask.company_name,
                        description=f"{subtask.company_name}: evidence for {metric} in {intent.resolved_question}",
                        query_terms=terms,
                    )
                )

        return slots

    def _slot_terms(self, intent: Any, metric: str) -> list[str]:
        terms = [metric]
        terms.extend(intent.years)
        if "margin" in metric.lower():
            terms.extend(["gross margin", "operating margin", "guidance", "outlook"])
        if "revenue" in metric.lower():
            terms.extend(["revenue", "sales", "growth"])
        if "income" in metric.lower():
            terms.extend(["income", "profit"])
        return self.session._dedupe_strings(terms)

    @staticmethod
    def _slug(value: str) -> str:
        slug = "".join(ch if ch.isalnum() else "_" for ch in value.lower()).strip("_")
        return slug or "topic"

    @staticmethod
    def _join_readable(values: list[str]) -> str:
        if not values:
            return ""
        if len(values) == 1:
            return values[0]
        return f"{', '.join(values[:-1])} and {values[-1]}"
