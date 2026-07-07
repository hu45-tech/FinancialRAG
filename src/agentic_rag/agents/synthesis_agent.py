from __future__ import annotations

from typing import Any, Iterator

from src.agentic_rag.runtime import AgentRuntime
from src.agentic_rag.state import AgentState
from src.rag.research_session import ResearchAnswer, ResearchStep


class SynthesisAgent:
    def __init__(self, runtime: AgentRuntime | Any):
        self.runtime = runtime if isinstance(runtime, AgentRuntime) else AgentRuntime(runtime)
        self.session = self.runtime.session

    def stream_answer(self, state: AgentState) -> Iterator[str]:
        if state.answer_mode == "clarify":
            yield self._clarify_answer()
            return

        context = self._context_from_state(state)
        if hasattr(self.session.api_processor, "stream_research_answer_from_context"):
            yield from self.session.api_processor.stream_research_answer_from_context(
                question=state.resolved_question,
                rag_context=context,
                model=self.runtime.model_for("synthesis"),
            )
            return

        yield self.answer_text(state)

    def answer_text(self, state: AgentState) -> str:
        if state.answer_mode == "clarify":
            return self._clarify_answer()

        return self.session.api_processor.get_research_answer_from_context(
            question=state.resolved_question,
            rag_context=self._context_from_state(state),
            model=self.runtime.model_for("synthesis"),
        )

    def finalize(self, state: AgentState, answer_text: str) -> ResearchAnswer:
        selected_evidence = self._selected_evidence(state)
        self._merge_selected_evidence_memory(selected_evidence, state.intent)
        citations = self.session._dedupe_citations(record.citation for record in selected_evidence)

        state.trace_steps.append(
            ResearchStep(
                step="synthesize_answer",
                query=state.resolved_question,
                retrieved_pages=sorted({citation.page for citation in citations}),
                notes="Synthesized the final answer from the audited evidence ledger.",
            )
        )
        research_answer = ResearchAnswer(
            answer=answer_text,
            citations=citations,
            companies=state.focused_companies,
            trace=state.trace_steps,
            follow_up_context={},
        )
        if state.intent is not None:
            self.session._update_research_state(state.intent, research_answer)
        state.trace_steps.append(
            ResearchStep(
                step="update_state",
                query=state.resolved_question,
                retrieved_pages=[],
                notes="Updated session memory for follow-up questions.",
            )
        )
        research_answer.trace = state.trace_steps
        research_answer.follow_up_context = self.session._current_follow_up_context()
        if state.intent is not None:
            self.session._record_turn(state.user_question, state.intent, research_answer)
        state.final_answer = answer_text
        return research_answer

    def _context_from_state(self, state: AgentState) -> str:
        selected_evidence = self.selected_evidence(state)
        context = self.runtime.contexts.synthesis(state, selected_evidence)
        return self.runtime.contexts.format_synthesis_context(context)

    def selected_evidence(self, state: AgentState) -> list[Any]:
        return self._selected_evidence(state)

    def _selected_evidence(self, state: AgentState) -> list[Any]:
        return self.session._dedupe_evidence(list(state.evidence_records))

    def _merge_selected_evidence_memory(self, records: list[Any], intent: Any = None) -> None:
        seen = {
            (record.company_name, record.citation.doc_id, record.citation.page, record.query)
            for record in self.session.evidence_memory
        }
        for record in records:
            key = (record.company_name, record.citation.doc_id, record.citation.page, record.query)
            if key in seen:
                continue
            seen.add(key)
            self.session.evidence_memory.append(record)
        if len(self.session.evidence_memory) > self.session.config.max_evidence_records:
            self.session.evidence_memory = self.session.evidence_memory[-self.session.config.max_evidence_records :]

    @staticmethod
    def _clarify_answer() -> str:
        return (
            "I need a company name or enough prior research context to continue. "
            "Please mention the company or clarify the research target."
        )
