from __future__ import annotations

from dataclasses import asdict
from typing import Any, Iterator

from src.agentic_rag.agents import (
    PlannerAgent,
    QueryRewriterAgent,
    RagAgent,
    SufficientContextAgent,
    SynthesisAgent,
)
from src.agentic_rag.runtime import AgentRuntime
from src.agentic_rag.state import (
    AgentState,
    EvidenceItem,
    RetrievalStat,
    SearchQuery,
    agent_event,
    evidence_reducer,
)
from src.rag.research_session import EvidenceRecord, ResearchAnswer, ResearchStep


class AgenticResearchGraph:
    def __init__(self, session: Any):
        self.session = session
        self.runtime = AgentRuntime(session)
        self.planner = PlannerAgent(self.runtime)
        self.rewriter = QueryRewriterAgent(self.runtime)
        self.rag = RagAgent(self.runtime)
        self.gate = SufficientContextAgent(self.runtime)
        self.synthesis = SynthesisAgent(self.runtime)
        self.workflow_nodes = {
            "planner",
            "memory_or_clarify",
            "rewrite",
            "retrieve",
            "gate",
            "rewrite_missing",
            "synthesis",
        }
        self.workflow = self._compile_langgraph_workflow()

    def run(self, question: str) -> ResearchAnswer:
        final_answer: ResearchAnswer | None = None
        for event in self.stream(question):
            if event.get("event") == "done":
                final_answer = event["payload"]
        if final_answer is None:
            return ResearchAnswer(answer="No answer was produced.")
        return final_answer

    def stream(self, question: str) -> Iterator[dict[str, Any]]:
        emitted = 0
        checkpoint_memory = self.session.load_checkpoint_research_memory()
        initial_state: dict[str, Any] = {
            "question": question,
            "events": [],
            "active_queries": [],
            "last_items": [],
            "last_stats": [],
            "research_memory": checkpoint_memory,
        }

        stream_config = self.session.checkpoint_config() if self.session.checkpointer else None
        for graph_state in self.workflow.stream(initial_state, stream_config, stream_mode="values"):
            events = graph_state.get("events", [])
            while emitted < len(events):
                yield events[emitted]
                emitted += 1

    def _node_planner(self, graph_state: dict[str, Any]) -> dict[str, Any]:
        state = self.planner.plan(graph_state["question"])
        if graph_state.get("research_memory") is not None:
            state.research_memory = graph_state["research_memory"]
        self._seed_trace(state)
        graph_state["state"] = state
        graph_state["events"].append(self._plan_event(state))
        return graph_state

    def _node_memory_or_clarify(self, graph_state: dict[str, Any]) -> dict[str, Any]:
        state: AgentState = graph_state["state"]
        if state.answer_mode != "answer_from_memory":
            return graph_state

        records = (
            self.session._matching_evidence(state.intent)
            if state.intent is not None
            else self.session.evidence_memory.copy()
        )
        state.evidence_records.extend(records)
        state.evidence.extend(self._evidence_items_from_records(records))
        state.trace_steps.append(
            ResearchStep(
                step="reuse_evidence",
                query=state.resolved_question,
                retrieved_pages=sorted({record.citation.page for record in records}),
                notes=f"Reused {len(records)} evidence records from session memory.",
            )
        )
        state.trace_steps.append(
            ResearchStep(
                step="retrieve_more",
                query=state.resolved_question,
                retrieved_pages=[],
                notes="Skipped retrieval because prior evidence was sufficient for this turn.",
            )
        )
        return graph_state

    def _node_rewrite(self, graph_state: dict[str, Any]) -> dict[str, Any]:
        state: AgentState = graph_state["state"]
        if state.loop_count == 0 and not state.search_queries:
            state.search_queries = self.rewriter.initial_queries(state)
            state.trace_steps.append(
                ResearchStep(
                    step="plan_queries",
                    query=state.resolved_question,
                    retrieved_pages=[],
                    notes=f"Planned {len(state.search_queries)} retrieval query/queries for agentic RAG.",
                )
            )

        queries = state.search_queries[: self.session.config.max_queries_per_loop]
        graph_state["active_queries"] = queries
        if queries:
            graph_state["events"].append(self._rewrite_event(state, queries))
        return graph_state

    def _node_retrieve(self, graph_state: dict[str, Any]) -> dict[str, Any]:
        state: AgentState = graph_state["state"]
        queries: list[SearchQuery] = graph_state.get("active_queries", [])
        query_items, stats = self.rag.execute_queries(state, queries)
        state.retrieval_stats.extend(stats)
        previous_count = len(state.evidence)
        state.evidence = evidence_reducer(
            state.evidence,
            query_items,
            max_per_slot=self.session.config.max_evidence_per_slot,
            max_total=self.session.config.max_evidence_total,
        )
        state.evidence_records = self._records_from_evidence(state)
        self._append_retrieval_trace(state, queries, stats, len(query_items), previous_count, len(state.evidence))
        graph_state["last_items"] = query_items
        graph_state["last_stats"] = stats
        graph_state["events"].append(self._tool_event(state, queries, query_items, stats))
        state.loop_count += 1
        return graph_state

    def _node_gate(self, graph_state: dict[str, Any]) -> dict[str, Any]:
        state: AgentState = graph_state["state"]
        state.sufficiency = self.gate.judge(state)
        state.is_sufficient = state.sufficiency.is_sufficient
        graph_state["events"].append(self._gate_event(state))
        return graph_state

    def _node_rewrite_missing(self, graph_state: dict[str, Any]) -> dict[str, Any]:
        state: AgentState = graph_state["state"]
        state.search_queries = self.rewriter.rewrite_missing(state)
        graph_state["active_queries"] = []
        return graph_state

    def _node_synthesis(self, graph_state: dict[str, Any]) -> dict[str, Any]:
        state: AgentState = graph_state["state"]
        parts: list[str] = []
        graph_state["events"].append(agent_event("status", message="Synthesis: generating the final answer"))
        for delta in self.synthesis.stream_answer(state):
            if not delta:
                continue
            parts.append(delta)
            graph_state["events"].append(agent_event("delta", text=delta))
        answer = self.synthesis.finalize(state, "".join(parts))
        state.research_memory = self.runtime.memory_updater.update(
            state,
            answer,
            self.synthesis.selected_evidence(state),
        )
        graph_state["research_memory"] = state.research_memory
        graph_state["final_answer"] = answer
        graph_state["events"].append(agent_event("done", payload=answer))
        return graph_state

    def _route_after_planner(self, graph_state: dict[str, Any]) -> str:
        state: AgentState = graph_state["state"]
        if state.answer_mode in {"clarify", "answer_from_memory"}:
            return "memory_or_clarify"
        return "rewrite"

    def _route_after_rewrite(self, graph_state: dict[str, Any]) -> str:
        if graph_state.get("active_queries"):
            return "retrieve"
        return "synthesis"

    def _route_after_gate(self, graph_state: dict[str, Any]) -> str:
        state: AgentState = graph_state["state"]
        if state.is_sufficient or state.loop_count >= self.session.config.max_agent_loops:
            return "synthesis"
        return "rewrite_missing"

    def _seed_trace(self, state: AgentState) -> None:
        notes = getattr(state.intent, "notes", "") if state.intent is not None else ""
        state.trace_steps.append(
            ResearchStep(
                step="resolve_intent",
                query=state.user_question,
                retrieved_pages=[],
                notes=notes,
            )
        )
        state.trace_steps.append(
            ResearchStep(
                step="agent_plan",
                query=state.resolved_question,
                retrieved_pages=[],
                notes=f"Mode={state.answer_mode}; slots={len(state.required_slots)}; companies={len(state.focused_companies)}.",
            )
        )

    def _append_retrieval_trace(
        self,
        state: AgentState,
        queries: list[SearchQuery],
        stats: list[RetrievalStat],
        raw_count: int,
        previous_count: int,
        reduced_count: int,
    ) -> None:
        pages = sorted(
            {
                int(item.citation.page)
                for item in state.evidence
                if getattr(item.citation, "page", None) is not None
            }
        )
        ok_count = sum(1 for stat in stats if stat.status == "ok")
        skipped_count = sum(1 for stat in stats if stat.status == "skipped")
        error_count = sum(1 for stat in stats if stat.status == "error")
        state.trace_steps.append(
            ResearchStep(
                step="retrieve",
                query=f"{len(queries)} search direction(s)",
                company_name=", ".join(sorted({query.company_name for query in queries})),
                retrieved_pages=pages,
                notes=(
                    f"Parallel RAG returned {raw_count} raw block(s); reducer kept "
                    f"{reduced_count} total block(s) from {previous_count} previous block(s). "
                    f"Corpus status: ok={ok_count}, skipped={skipped_count}, error={error_count}."
                ),
            )
        )
        state.trace_steps.append(
            ResearchStep(
                step="answer",
                query=f"{len(queries)} search direction(s)",
                company_name=", ".join(sorted({query.company_name for query in queries})),
                retrieved_pages=pages,
                notes="Prepared retrieved context for audited synthesis.",
            )
        )

    def _plan_event(self, state: AgentState) -> dict[str, Any]:
        if state.answer_mode == "answer_from_memory":
            message = "Planning: answer from session memory"
        elif state.answer_mode == "clarify":
            message = "Planning: clarification is required"
        else:
            message = f"Planning: {len(state.required_slots)} evidence slot(s) across {len(state.focused_companies)} company group(s)"
        return agent_event(
            "plan",
            message=message,
            answer_mode=state.answer_mode,
            resolved_question=state.resolved_question,
            subtasks=[asdict(subtask) for subtask in state.subtasks],
            required_slots=[asdict(slot) for slot in state.required_slots],
        )

    def _rewrite_event(self, state: AgentState, queries: list[SearchQuery]) -> dict[str, Any]:
        return agent_event(
            "rewrite",
            message=f"Rewriting: prepared {len(queries)} retrieval query/queries for loop {state.loop_count + 1}",
            loop_count=state.loop_count + 1,
            queries=[asdict(query) for query in queries],
        )

    def _tool_event(
        self,
        state: AgentState,
        queries: list[SearchQuery],
        items: list[EvidenceItem],
        stats: list[RetrievalStat] | None = None,
    ) -> dict[str, Any]:
        stats = stats or []
        if queries:
            ok_count = sum(1 for stat in stats if stat.status == "ok")
            skipped_count = sum(1 for stat in stats if stat.status == "skipped")
            error_count = sum(1 for stat in stats if stat.status == "error")
            corpus_count = len({stat.corpus for stat in stats}) or len(RagAgent.CORPORA)
            message = (
                f"Retrieving: {len(queries)} direction(s), {corpus_count} corpora, "
                f"{len(items)} raw block(s), {len(state.evidence)} kept "
                f"(ok={ok_count}, skipped={skipped_count}, error={error_count})"
            )
        else:
            message = f"State memory: reused {len(items)} evidence block(s)"
        return agent_event(
            "tool",
            message=message,
            loop_count=state.loop_count,
            queries=[asdict(query) for query in queries],
            corpora=[asdict(stat) for stat in stats],
            results=self._public_results(items),
            kept_results=self._public_results(state.evidence),
        )

    def _gate_event(self, state: AgentState) -> dict[str, Any]:
        result = state.sufficiency
        if result.is_sufficient:
            message = "Gate: evidence is sufficient"
        elif state.loop_count >= self.session.config.max_agent_loops:
            message = "Gate: max loops reached, answer will be conservative"
        else:
            message = f"Gate: missing {len(result.missing_slots)} slot(s), looping back"
        return agent_event(
            "gate",
            message=message,
            loop_count=state.loop_count,
            is_sufficient=result.is_sufficient,
            filled_slots=result.filled_slots,
            missing_slots=result.missing_slots,
            weak_slots=result.weak_slots,
            next_queries=result.next_queries,
            reason=result.reason,
        )

    def _public_results(self, items: list[EvidenceItem]) -> list[dict[str, Any]]:
        results = []
        seen = set()
        for item in items:
            result = dict(item.result)
            key = (item.company_name, result.get("doc_id", ""), result.get("page"))
            if key in seen:
                continue
            seen.add(key)
            result["company_name"] = item.company_name
            result["query"] = item.query
            result["corpus"] = item.corpus
            result["score"] = item.score
            results.append(self._json_safe_result(result))
        return results

    def _json_safe_result(self, result: dict[str, Any]) -> dict[str, Any]:
        safe = {}
        for key, value in result.items():
            if hasattr(value, "item"):
                value = value.item()
            if isinstance(value, (int, float, str, bool)) or value is None:
                safe[key] = value
            elif isinstance(value, list):
                safe[key] = [item.item() if hasattr(item, "item") else item for item in value]
            else:
                safe[key] = str(value)
        return safe

    def _evidence_items_from_records(self, records: list[EvidenceRecord]) -> list[EvidenceItem]:
        return [
            EvidenceItem(
                slot_ids=record.slot_ids,
                company_name=record.company_name,
                query=record.query,
                result=dict(record.result),
                citation=record.citation,
                corpus=record.source or "session_state_memory",
                score=record.score,
            )
            for record in records
        ]

    def _records_from_evidence(self, state: AgentState) -> list[EvidenceRecord]:
        records: list[EvidenceRecord] = []
        for item in state.evidence:
            records.append(
                EvidenceRecord(
                    company_name=item.company_name,
                    query=item.query,
                    result=item.result,
                    citation=item.citation,
                    turn_index=len(self.session.turns),
                    years=state.years.copy(),
                    metrics=state.metrics.copy(),
                    slot_ids=item.slot_ids.copy(),
                    source=item.corpus,
                    score=item.score,
                )
            )
        return self.session._dedupe_evidence(records)

    def _compile_langgraph_workflow(self) -> Any:
        try:
            from langgraph.graph import END, StateGraph
        except Exception as exc:
            raise RuntimeError("LangGraph is required for AgenticResearchGraph.") from exc

        workflow = StateGraph(dict)
        workflow.add_node("planner", self._node_planner)
        workflow.add_node("memory_or_clarify", self._node_memory_or_clarify)
        workflow.add_node("rewrite", self._node_rewrite)
        workflow.add_node("retrieve", self._node_retrieve)
        workflow.add_node("gate", self._node_gate)
        workflow.add_node("rewrite_missing", self._node_rewrite_missing)
        workflow.add_node("synthesis", self._node_synthesis)

        workflow.set_entry_point("planner")
        workflow.add_conditional_edges(
            "planner",
            self._route_after_planner,
            {
                "memory_or_clarify": "memory_or_clarify",
                "rewrite": "rewrite",
            },
        )
        workflow.add_edge("memory_or_clarify", "gate")
        workflow.add_conditional_edges(
            "rewrite",
            self._route_after_rewrite,
            {
                "retrieve": "retrieve",
                "synthesis": "synthesis",
            },
        )
        workflow.add_edge("retrieve", "gate")
        workflow.add_conditional_edges(
            "gate",
            self._route_after_gate,
            {
                "rewrite_missing": "rewrite_missing",
                "synthesis": "synthesis",
            },
        )
        workflow.add_edge("rewrite_missing", "rewrite")
        workflow.add_edge("synthesis", END)
        return workflow.compile(checkpointer=self.session.checkpointer)
