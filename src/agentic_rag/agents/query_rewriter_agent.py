from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from src.agentic_rag.runtime import AgentRuntime
from src.agentic_rag.state import AgentState, EvidenceSlot, SearchQuery


class QueryRewriterAgent:
    def __init__(self, runtime: AgentRuntime | Any):
        self.runtime = runtime if isinstance(runtime, AgentRuntime) else AgentRuntime(runtime)
        self.session = self.runtime.session

    def initial_queries(self, state: AgentState) -> list[SearchQuery]:
        if state.answer_mode != "retrieve_then_answer":
            return []

        llm_queries = self._queries_from_light_model(state)
        if llm_queries:
            return llm_queries[: self.session.config.max_queries_per_loop]

        legacy_queries = self.session._plan_queries(state.intent)
        queries: list[SearchQuery] = []
        for legacy_query in legacy_queries:
            slot_ids = [
                slot.id
                for slot in state.required_slots
                if not slot.company_name or slot.company_name == legacy_query.company_name
            ]
            queries.append(
                SearchQuery(
                    id=f"query_{len(queries) + 1}",
                    company_name=legacy_query.company_name,
                    query=self._with_memory_context(legacy_query.query, state),
                    slot_ids=slot_ids,
                    retrieval_mode=self._retrieval_mode(),
                    reason="Initial self-contained research query from planner.",
                )
            )

        return queries[: self.session.config.max_queries_per_loop]

    def rewrite_missing(self, state: AgentState) -> list[SearchQuery]:
        llm_queries = self._queries_from_light_model(state)
        if llm_queries:
            return llm_queries[: self.session.config.max_queries_per_loop]

        missing_slots = [
            slot for slot in state.required_slots if slot.id in set(state.sufficiency.missing_slots)
        ]
        queries: list[SearchQuery] = []
        for slot in missing_slots:
            query = self._query_for_slot(slot, state)
            if not slot.company_name:
                continue
            queries.append(
                SearchQuery(
                    id=f"query_{state.loop_count + 1}_{len(queries) + 1}",
                    company_name=slot.company_name,
                    query=self._with_memory_context(query, state),
                    slot_ids=[slot.id],
                    retrieval_mode=self._retrieval_mode(prefer_hybrid=True),
                    reason=f"Follow-up query for missing evidence slot: {slot.description}",
                )
            )

        if state.sufficiency.next_queries and not queries:
            for next_query in state.sufficiency.next_queries:
                for company in state.focused_companies:
                    queries.append(
                        SearchQuery(
                            id=f"gate_query_{state.loop_count + 1}_{len(queries) + 1}",
                            company_name=company,
                            query=self._with_memory_context(next_query, state),
                            slot_ids=[],
                            retrieval_mode=self._retrieval_mode(prefer_hybrid=True),
                            reason="Gate-suggested follow-up query.",
                        )
                    )

        return self._dedupe_queries(queries)[: self.session.config.max_queries_per_loop]

    def _query_for_slot(self, slot: EvidenceSlot, state: AgentState) -> str:
        terms = [slot.description, state.resolved_question, *slot.query_terms]
        if state.loop_count > 0:
            terms.extend(["outlook", "guidance", "reported", "actual", "financial results"])
        if any("margin" in term.lower() for term in terms):
            terms.extend(["gross margin", "GAAP gross margin", "non-GAAP gross margin"])
        return " ".join(self.session._dedupe_strings(terms))

    def _with_memory_context(self, query: str, state: AgentState) -> str:
        parts = [query]
        memory = state.memory_context
        company = memory.last_company
        if company and company.lower() not in query.lower():
            parts.append(f"Company: {company}.")
        for year in memory.last_years:
            if year not in query:
                parts.append(f"Year: {year}.")
        missing_metrics = [
            metric for metric in memory.last_metrics if metric.lower() not in query.lower()
        ]
        if missing_metrics and len(query.split()) <= 14:
            parts.append(f"Metrics/topics: {', '.join(missing_metrics)}.")
        return " ".join(parts)

    def _queries_from_light_model(self, state: AgentState) -> list[SearchQuery]:
        processor = getattr(self.session.api_processor, "processor", None)
        if processor is None or not hasattr(processor, "send_message"):
            return []
        try:
            payload = self._rewrite_with_light_model(processor, state)
        except Exception:
            return []

        valid_slot_ids = {slot.id for slot in state.required_slots}
        known_companies = set(state.focused_companies)
        queries: list[SearchQuery] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            company = str(item.get("company_name") or "").strip()
            query = str(item.get("query") or "").strip()
            if not company or not query:
                continue
            if known_companies and company not in known_companies:
                continue
            slot_ids = [str(slot_id) for slot_id in item.get("slot_ids", []) if str(slot_id) in valid_slot_ids]
            if state.sufficiency.missing_slots and not set(slot_ids).intersection(state.sufficiency.missing_slots):
                continue
            queries.append(
                SearchQuery(
                    id=f"llm_query_{state.loop_count + 1}_{len(queries) + 1}",
                    company_name=company,
                    query=self._with_memory_context(query, state),
                    slot_ids=slot_ids,
                    retrieval_mode=self._retrieval_mode(prefer_hybrid=bool(state.sufficiency.missing_slots)),
                    reason=str(item.get("reason") or "Light-model rewritten search direction."),
                )
            )
        return self._dedupe_queries(queries)

    def _rewrite_with_light_model(self, processor: Any, state: AgentState) -> list[dict[str, Any]]:
        class SearchQuerySchema(BaseModel):
            company_name: str = Field(description="Company name to search within.")
            query: str = Field(description="Self-contained financial search query.")
            slot_ids: list[str] = Field(default_factory=list)
            reason: str = ""

        class SearchQueriesSchema(BaseModel):
            queries: list[SearchQuerySchema] = Field(default_factory=list)

        system_content = """
You are the Query Rewriter Agent in an Agentic RAG system for financial reports.
Create precise, self-contained search queries. Use memory only to resolve pronouns,
companies, years, and metrics; do not answer the user.

Rules:
- Preserve the exact company names from the evidence slots when present.
- If missing_slots is non-empty, focus only on those slots.
- For guidance or forecast questions, include financial report terms such as outlook, guidance, expected, GAAP, non-GAAP.
- Return JSON only.
"""
        context = self.runtime.contexts.rewriter(state)
        human_content = json.dumps(
            self.runtime.contexts.to_payload(context),
            ensure_ascii=False,
            indent=2,
        )
        result = processor.send_message(
            model=self.runtime.model_for("rewriter"),
            temperature=0,
            system_content=system_content,
            human_content=human_content,
            is_structured=True,
            response_format=SearchQueriesSchema,
        )
        response_data = getattr(processor, "response_data", None)
        if response_data is not None:
            self.session.api_processor.response_data = response_data
        if isinstance(result, dict):
            return list(result.get("queries", []))
        return []

    def _retrieval_mode(self, prefer_hybrid: bool = False) -> str:
        if self.session.config.full_context:
            return "full_context"
        if self.session.config.retrieval_mode == "hybrid" or prefer_hybrid:
            return "hybrid"
        return "vector"

    @staticmethod
    def _dedupe_queries(queries: list[SearchQuery]) -> list[SearchQuery]:
        deduped = []
        seen = set()
        for query in queries:
            key = (query.company_name.lower(), query.query.lower())
            if key in seen:
                continue
            seen.add(key)
            deduped.append(query)
        return deduped
