from pathlib import Path
from dataclasses import asdict
import json
import pickle
import time
from types import SimpleNamespace

import pandas as pd
from fastapi.testclient import TestClient

from src.agentic_rag.graph import AgenticResearchGraph
from src.agentic_rag.state import (
    AgentState,
    EvidenceItem,
    EvidenceSlot,
    ResearchMemory,
    SearchQuery,
    SufficiencyResult,
    evidence_reducer,
)
from src.agentic_rag.agents.planner_agent import PlannerAgent
from src.agentic_rag.agents.rag_agent import RagAgent
from src.agentic_rag.agents.query_rewriter_agent import QueryRewriterAgent
from src.agentic_rag.agents.sufficient_context_agent import SufficientContextAgent
from src.agentic_rag.memory import MemoryUpdater
from src.rag.research_session import Citation, EvidenceRecord, ResearchAnswer, ResearchConfig, ResearchSession


class AgenticFakeAPI:
    def __init__(self):
        self.answer_calls = []
        self.rephrased_calls = []

    def get_rephrased_questions(self, original_question, companies):
        self.rephrased_calls.append((original_question, companies))
        return {company: f"{original_question} for {company}" for company in companies}

    def get_research_answer_from_context(self, question, rag_context, model):
        self.answer_calls.append((question, rag_context, model))
        if "Evidence audit note" in rag_context:
            return f"CONSERVATIVE: {question}"
        return f"Answer for: {question}"


class ClarifyingFollowUpAPI(AgenticFakeAPI):
    def resolve_research_intent(self, message, state, conversation, known_companies, model):
        if "Apple Inc." in message:
            return {
                "resolved_question": message,
                "intent_type": "lookup",
                "companies": ["Apple Inc."],
                "years": ["2023"],
                "metrics": ["revenue"],
                "needs_retrieval": True,
                "answer_style": "concise",
                "notes": "Initial explicit company.",
            }
        return {
            "resolved_question": message,
            "intent_type": "clarify",
            "companies": [],
            "years": [],
            "metrics": ["operating income"],
            "needs_retrieval": False,
            "answer_style": "clarify",
            "notes": "Model failed to resolve the follow-up.",
        }


class RewritingAPI(AgenticFakeAPI):
    def __init__(self):
        super().__init__()
        self.processor = RewriteProcessor(self)
        self.rewrite_calls = []


class RagPlanningAPI(AgenticFakeAPI):
    def __init__(self):
        super().__init__()
        self.processor = RagPlanningProcessor(self)
        self.plan_calls = []


class PlannerPayloadAPI(AgenticFakeAPI):
    def __init__(self):
        super().__init__()
        self.processor = PlannerPayloadProcessor(self)
        self.planner_calls = []


class GatePlanningAPI(AgenticFakeAPI):
    def __init__(self):
        super().__init__()
        self.processor = GatePlanningProcessor(self)
        self.gate_calls = []


class InsufficientGateAPI(AgenticFakeAPI):
    def __init__(self):
        super().__init__()
        self.processor = InsufficientGateProcessor(self)
        self.gate_calls = []


class RewriteProcessor:
    def __init__(self, api):
        self.api = api
        self.response_data = {}

    def send_message(self, model, temperature, system_content, human_content, is_structured, response_format):
        if response_format.__name__ != "SearchQueriesSchema":
            raise ValueError("RewriteProcessor only handles rewriter payloads.")
        payload = json.loads(human_content)
        self.api.rewrite_calls.append(
            {
                "resolved_question": payload["resolved_question"],
                "required_slots": payload["required_slots"],
                "focused_companies": payload["focused_companies"],
                "years": payload["years"],
                "metrics": payload["metrics"],
                "missing_slots": payload["missing_slots"],
                "recent_evidence_refs": payload["recent_evidence_refs"],
                "model": model,
                "payload_keys": set(payload),
                "system_content": system_content,
            }
        )
        return {
            "queries": [
                {
                    "company_name": "Apple Inc.",
                    "query": "Apple Inc. revenue 2023 annual report",
                    "slot_ids": [payload["required_slots"][0]["id"]],
                    "reason": "Use the light rewriter model.",
                }
            ]
        }


class PlannerPayloadProcessor:
    def __init__(self, api):
        self.api = api
        self.response_data = {}

    def send_message(self, model, temperature, system_content, human_content, is_structured, response_format):
        if response_format.__name__ != "IntentSchema":
            raise ValueError("PlannerPayloadProcessor only handles planner payloads.")
        payload = json.loads(human_content)
        self.api.planner_calls.append(
            {
                "model": model,
                "payload_keys": set(payload),
                "latest_user_question": payload["latest_user_question"],
                "research_memory": payload["research_memory"],
                "known_companies": payload["known_companies"],
                "recent_turn_summaries": payload["recent_turn_summaries"],
            }
        )
        return {
            "resolved_question": payload["latest_user_question"],
            "intent_type": "lookup",
            "companies": ["Apple Inc."],
            "years": ["2023"],
            "metrics": ["revenue"],
            "needs_retrieval": True,
            "answer_style": "concise",
            "notes": "Planned from minimal context.",
        }


class RagPlanningProcessor:
    def __init__(self, api):
        self.api = api
        self.response_data = {}

    def send_message(self, model, temperature, system_content, human_content, is_structured, response_format):
        if response_format.__name__ != "RetrievalPlansSchema":
            raise ValueError("RagPlanningProcessor only handles RAG planning payloads.")
        payload = json.loads(human_content)
        self.api.plan_calls.append(
            {
                "model": model,
                "search_queries": payload["search_queries"],
                "retrieval_mode": payload["retrieval_mode"],
                "loop_count": payload["loop_count"],
                "missing_slots": payload["missing_slots"],
                "corpus_hints": payload["corpus_hints"],
                "payload_keys": set(payload),
                "system_content": system_content,
            }
        )
        return {
            "plans": [
                {
                    "query_id": payload["search_queries"][0]["query_id"],
                    "corpora": ["dense_vector_chunks", "document_scope_catalog"],
                    "reason": "Use semantic search plus report metadata only.",
                }
            ]
        }


class GatePlanningProcessor:
    def __init__(self, api):
        self.api = api
        self.response_data = {}

    def send_message(self, model, temperature, system_content, human_content, is_structured, response_format):
        if response_format.__name__ != "SufficiencySchema":
            raise ValueError("GatePlanningProcessor only handles SCA payloads.")
        payload = json.loads(human_content)
        self.api.gate_calls.append(
            {
                "model": model,
                "required_slots": payload["required_slots"],
                "evidence_ledger": payload["evidence_ledger"],
                "loop_count": payload["loop_count"],
                "payload_keys": set(payload),
                "system_content": system_content,
            }
        )
        return {
            "is_sufficient": True,
            "filled_slots": [slot["id"] for slot in payload["required_slots"]],
            "missing_slots": [],
            "weak_slots": [],
            "next_queries": [],
            "reason": "Enough context.",
        }


class InsufficientGateProcessor:
    def __init__(self, api):
        self.api = api
        self.response_data = {}

    def send_message(self, model, temperature, system_content, human_content, is_structured, response_format):
        if response_format.__name__ != "SufficiencySchema":
            raise ValueError("InsufficientGateProcessor only handles SCA payloads.")
        payload = json.loads(human_content)
        missing = [slot["id"] for slot in payload["required_slots"]]
        self.api.gate_calls.append({"payload": payload, "missing": missing})
        return {
            "is_sufficient": False,
            "filled_slots": [],
            "missing_slots": missing,
            "weak_slots": missing[:1],
            "next_queries": ["targeted follow-up query"],
            "reason": "Still missing supporting context.",
        }


class SequencedRetriever:
    def __init__(self, texts=None):
        self.calls = []
        self.texts = texts or ["Apple Inc. reported revenue growth in 2023."]

    def retrieve_by_company_name(self, company_name, query, top_n, return_parent_pages):
        self.calls.append(
            {
                "company_name": company_name,
                "query": query,
                "top_n": top_n,
                "return_parent_pages": return_parent_pages,
            }
        )
        index = min(len(self.calls) - 1, len(self.texts) - 1)
        return [
            {
                "doc_id": f"{company_name}-doc-{index}",
                "page": 10 + index,
                "text": self.texts[index],
                "retrieval_score": 0.9,
                "distance": 0.9,
            }
        ]


def make_agentic_session(api=None, retriever=None, **config_overrides):
    test_config = {
        "retrieval_mode": "vector",
        "llm_reranking": False,
    }
    test_config.update(config_overrides)
    config = ResearchConfig(
        root_path=Path("unused"),
        subset_path=Path("missing-subset.csv"),
        answering_model="test-model",
        top_n_retrieval=3,
        **test_config,
    )
    session = ResearchSession(
        config=config,
        api_processor=api or AgenticFakeAPI(),
        vector_retriever=retriever or SequencedRetriever(),
    )
    session._companies_df = pd.DataFrame(
        [
            {"company_name": "Apple Inc.", "sha1": "apple-sha1"},
            {"company_name": "Microsoft Corp.", "sha1": "microsoft-sha1"},
            {"company_name": "ACRES Commercial Realty Corp.", "sha1": "acres-sha1"},
        ]
    )
    return session


def test_agentic_graph_compiles_real_langgraph_nodes():
    graph = AgenticResearchGraph(make_agentic_session())

    compiled_nodes = set(graph.workflow.nodes)

    assert graph.workflow_nodes <= compiled_nodes


def test_research_memory_is_json_and_pickle_serializable():
    memory = ResearchMemory(
        focused_companies=["Apple Inc."],
        years=["2023"],
        metrics=["revenue"],
        last_question_type="lookup",
        last_resolved_question="What was Apple Inc. revenue in 2023?",
        last_answer_summary="Apple reported revenue growth.",
        recent_evidence_refs=[
            {
                "company_name": "Apple Inc.",
                "doc_id": "apple-doc",
                "page": 10,
                "query": "Apple Inc. revenue 2023",
                "years": ["2023"],
                "metrics": ["revenue"],
            }
        ],
        missing_slots=["slot_missing"],
        weak_slots=["slot_weak"],
    )

    encoded = json.dumps(asdict(memory))
    restored = pickle.loads(pickle.dumps(memory))

    assert "Apple Inc." in encoded
    assert restored == memory


def test_same_thread_restores_research_memory_from_checkpointer(tmp_path):
    checkpoint_path = tmp_path / "checkpoints.sqlite3"
    thread_id = "research-thread"
    first_session = make_agentic_session(
        checkpoint_db_path=checkpoint_path,
        thread_id=thread_id,
    )

    first_session.ask("What was Apple Inc. revenue in 2023?")

    second_session = make_agentic_session(
        checkpoint_db_path=checkpoint_path,
        thread_id=thread_id,
    )
    restored = second_session.load_checkpoint_research_memory()

    assert restored is not None
    assert restored.focused_companies == ["Apple Inc."]
    assert restored.years == ["2023"]
    assert restored.metrics == ["revenue"]
    assert restored.last_question_type == "lookup"
    assert restored.last_resolved_question == "What was Apple Inc. revenue in 2023?"
    assert restored.recent_evidence_refs[0]["company_name"] == "Apple Inc."


def test_memory_updater_writes_answer_preview_and_light_evidence_refs(tmp_path):
    checkpoint_path = tmp_path / "checkpoints.sqlite3"
    session = make_agentic_session(
        checkpoint_db_path=checkpoint_path,
        thread_id="memory-ref-thread",
        retriever=SequencedRetriever(["Apple Inc. reported revenue growth in 2023."]),
    )

    answer = session.ask("What was Apple Inc. revenue in 2023?")
    memory = session.load_checkpoint_research_memory()
    ref = memory.recent_evidence_refs[0]

    assert memory.last_answer_summary == answer.answer
    assert {"evidence_id", "slot_id", "source", "score"} <= set(ref)
    assert ref["evidence_id"] == f"Apple Inc.|Apple Inc.-doc-0|10|{ref['slot_id']}"
    assert ref["source"] == "hybrid_retrieval"
    assert ref["score"] == 0.9
    assert "text" not in ref
    assert "result" not in ref


def test_different_threads_do_not_share_research_memory(tmp_path):
    checkpoint_path = tmp_path / "checkpoints.sqlite3"
    first_session = make_agentic_session(
        checkpoint_db_path=checkpoint_path,
        thread_id="thread-a",
    )

    first_session.ask("What was Apple Inc. revenue in 2023?")

    second_session = make_agentic_session(
        checkpoint_db_path=checkpoint_path,
        thread_id="thread-b",
    )

    assert second_session.load_checkpoint_research_memory() is None


def test_missing_and_weak_slots_are_persisted_for_next_rewriter_context(tmp_path):
    checkpoint_path = tmp_path / "checkpoints.sqlite3"
    thread_id = "missing-slot-thread"
    first_session = make_agentic_session(
        api=InsufficientGateAPI(),
        checkpoint_db_path=checkpoint_path,
        thread_id=thread_id,
        max_agent_loops=1,
        retriever=SequencedRetriever(["The CEO discussed AI demand and supply chain costs."]),
    )

    first_session.ask("What was Apple Inc. gross margin guidance in 2023?")
    memory = first_session.load_checkpoint_research_memory()

    assert memory.missing_slots
    assert memory.weak_slots == memory.missing_slots[:1]

    api = RewritingAPI()
    second_session = make_agentic_session(
        api=api,
        checkpoint_db_path=checkpoint_path,
        thread_id=thread_id,
        rewriter_model="light-test-model",
    )
    state = AgentState(
        user_question="test",
        resolved_question="What was Apple Inc. gross margin guidance in 2023?",
        focused_companies=["Apple Inc."],
        years=["2023"],
        metrics=["gross margin"],
        required_slots=[
            EvidenceSlot(
                id=memory.missing_slots[0],
                description="Apple Inc.: gross margin guidance",
                company_name="Apple Inc.",
                query_terms=["gross margin", "guidance"],
            )
        ],
        research_memory=second_session.load_checkpoint_research_memory(),
        sufficiency=SufficiencyResult(
            is_sufficient=False,
        ),
    )

    QueryRewriterAgent(second_session).rewrite_missing(state)

    assert api.rewrite_calls[0]["missing_slots"] == memory.missing_slots


def test_restored_checkpoint_state_can_continue_graph_run_and_stream(tmp_path):
    checkpoint_path = tmp_path / "checkpoints.sqlite3"
    thread_id = "continuation-thread"
    first_session = make_agentic_session(
        checkpoint_db_path=checkpoint_path,
        thread_id=thread_id,
    )
    first_session.ask("What was Apple Inc. revenue in 2023?")

    second_session = make_agentic_session(
        checkpoint_db_path=checkpoint_path,
        thread_id=thread_id,
    )
    answer = second_session.ask("What was Apple Inc. operating income in 2023?")
    events = list(second_session.ask_stream("What was Apple Inc. revenue in 2023?"))

    assert answer.companies == ["Apple Inc."]
    assert events[-1]["event"] == "done"
    assert events[-1]["payload"].companies == ["Apple Inc."]


def test_memory_updater_clarify_turn_does_not_clear_existing_memory():
    session = make_agentic_session()
    previous_ref = {
        "evidence_id": "Apple Inc.|apple-doc|10|slot_revenue",
        "slot_id": "slot_revenue",
        "company_name": "Apple Inc.",
        "doc_id": "apple-doc",
        "page": 10,
        "query": "Apple Inc. revenue 2023",
        "years": ["2023"],
        "metrics": ["revenue"],
        "source": "dense_vector_chunks",
        "score": 0.9,
    }
    state = AgentState(
        user_question="What about it?",
        resolved_question="What about it?",
        answer_mode="clarify",
        research_memory=ResearchMemory(
            focused_companies=["Apple Inc."],
            years=["2023"],
            metrics=["revenue"],
            last_answer_summary="Prior answer summary.",
            recent_evidence_refs=[previous_ref],
        ),
        sufficiency=SufficiencyResult(
            is_sufficient=True,
            missing_slots=["memory_context"],
        ),
        intent=SimpleNamespace(
            intent_type="clarify",
            resolved_question="What about it?",
            companies=[],
            years=[],
            metrics=[],
        ),
    )

    memory = MemoryUpdater(session).update(
        state,
        ResearchAnswer(answer="I need a company name or enough prior research context to continue."),
        selected_evidence=[],
    )

    assert memory.last_question_type == "clarify"
    assert memory.last_resolved_question == "What about it?"
    assert memory.focused_companies == ["Apple Inc."]
    assert memory.years == ["2023"]
    assert memory.metrics == ["revenue"]
    assert memory.last_answer_summary == "Prior answer summary."
    assert memory.recent_evidence_refs == [previous_ref]
    assert memory.missing_slots == ["memory_context"]


def test_memory_updater_empty_evidence_failure_keeps_valid_memory_but_records_gaps():
    session = make_agentic_session()
    previous_ref = {
        "evidence_id": "Apple Inc.|apple-doc|10|slot_revenue",
        "slot_id": "slot_revenue",
        "company_name": "Apple Inc.",
        "doc_id": "apple-doc",
        "page": 10,
        "query": "Apple Inc. revenue 2023",
        "years": ["2023"],
        "metrics": ["revenue"],
        "source": "dense_vector_chunks",
        "score": 0.9,
    }
    state = AgentState(
        user_question="What was margin guidance?",
        resolved_question="What was Apple Inc. margin guidance in 2023?",
        focused_companies=[],
        years=[],
        metrics=[],
        research_memory=ResearchMemory(
            focused_companies=["Apple Inc."],
            years=["2023"],
            metrics=["revenue"],
            last_answer_summary="Prior answer summary.",
            recent_evidence_refs=[previous_ref],
        ),
        sufficiency=SufficiencyResult(
            is_sufficient=False,
            missing_slots=["slot_margin"],
            weak_slots=["slot_margin"],
        ),
        is_sufficient=False,
        intent=SimpleNamespace(
            intent_type="lookup",
            resolved_question="What was Apple Inc. margin guidance in 2023?",
            companies=[],
            years=[],
            metrics=[],
        ),
    )

    memory = MemoryUpdater(session).update(
        state,
        ResearchAnswer(answer="CONSERVATIVE: evidence was incomplete."),
        selected_evidence=[],
    )

    assert memory.focused_companies == ["Apple Inc."]
    assert memory.years == ["2023"]
    assert memory.metrics == ["revenue"]
    assert memory.last_answer_summary == "Prior answer summary."
    assert memory.recent_evidence_refs == [previous_ref]
    assert memory.missing_slots == ["slot_margin"]
    assert memory.weak_slots == ["slot_margin"]

def _memory_test_record(
    company_name="Apple Inc.",
    doc_id="apple-doc",
    page=10,
    query="Apple Inc. revenue 2023",
    years=None,
    metrics=None,
    slot_ids=None,
    turn_index=0,
    score=0.9,
):
    return EvidenceRecord(
        company_name=company_name,
        query=query,
        result={"doc_id": doc_id, "page": page, "text": f"{company_name} evidence text", "retriever": "dense_vector_chunks"},
        citation=Citation(
            company_name=company_name,
            pdf_sha1=f"{company_name}-sha1",
            doc_id=doc_id,
            page=page,
            text_preview="preview",
        ),
        turn_index=turn_index,
        years=list(years or ["2023"]),
        metrics=list(metrics or ["revenue"]),
        slot_ids=list(slot_ids or ["slot_revenue"]),
        source="dense_vector_chunks",
        score=score,
    )


def test_memory_updater_applies_session_memory_windows():
    session = make_agentic_session(
        memory_company_window=1,
        memory_year_window=2,
        memory_metric_window=2,
        memory_evidence_ref_window=3,
    )
    previous_refs = [
        {
            "evidence_id": "old-relevant-1",
            "slot_id": "slot_revenue",
            "company_name": "Apple Inc.",
            "doc_id": "apple-old-1",
            "page": 11,
            "query": "Apple Inc. revenue 2023",
            "years": ["2023"],
            "metrics": ["revenue"],
            "source": "dense_vector_chunks",
            "score": 0.8,
        },
        {
            "evidence_id": "old-relevant-2",
            "slot_id": "slot_income",
            "company_name": "Apple Inc.",
            "doc_id": "apple-old-2",
            "page": 12,
            "query": "Apple Inc. operating income 2024",
            "years": ["2024"],
            "metrics": ["operating income"],
            "source": "parent_page_context",
            "score": 0.7,
        },
        {
            "evidence_id": "old-irrelevant",
            "slot_id": "slot_cash",
            "company_name": "Microsoft Corp.",
            "doc_id": "msft-old",
            "page": 20,
            "query": "Microsoft cash flow",
            "years": ["2020"],
            "metrics": ["cash flow"],
            "source": "dense_vector_chunks",
            "score": 0.6,
        },
    ]
    state = AgentState(
        user_question="test",
        resolved_question="Compare Apple Inc. revenue and operating income in 2024, 2023, and 2022.",
        focused_companies=["Apple Inc.", "Microsoft Corp."],
        years=["2024", "2023", "2022"],
        metrics=["revenue", "operating income", "cash flow"],
        required_slots=[EvidenceSlot(id="slot_revenue", description="Revenue", company_name="Apple Inc.")],
        research_memory=ResearchMemory(recent_evidence_refs=previous_refs),
        sufficiency=SufficiencyResult(is_sufficient=True),
        is_sufficient=True,
        intent=SimpleNamespace(
            intent_type="lookup",
            resolved_question="Compare Apple Inc. revenue and operating income in 2024, 2023, and 2022.",
            companies=["Apple Inc.", "Microsoft Corp."],
            years=["2024", "2023", "2022"],
            metrics=["revenue", "operating income", "cash flow"],
        ),
    )

    memory = MemoryUpdater(session).update(
        state,
        ResearchAnswer(answer="Apple evidence summary."),
        selected_evidence=[_memory_test_record(doc_id="apple-new", page=10, years=["2024"], metrics=["revenue"])],
    )

    assert memory.focused_companies == ["Apple Inc."]
    assert memory.years == ["2024", "2023"]
    assert memory.metrics == ["revenue", "operating income"]
    assert len(memory.recent_evidence_refs) == 3
    assert memory.recent_evidence_refs[0]["doc_id"] == "apple-new"
    assert {ref["evidence_id"] for ref in memory.recent_evidence_refs} == {
        "Apple Inc.|apple-new|10|slot_revenue",
        "old-relevant-1",
        "old-relevant-2",
    }


def test_conversation_summary_uses_memory_turn_window():
    session = make_agentic_session(memory_turn_window=2)
    for index in range(4):
        session.turns.append(
            SimpleNamespace(
                user_message=f"question {index}",
                resolved_question=f"resolved {index}",
                answer=f"answer {index}",
                companies=["Apple Inc."],
                citations=[],
            )
        )

    summaries = session._conversation_summary()

    assert [item["user_message"] for item in summaries] == ["question 2", "question 3"]


def test_prune_evidence_memory_keeps_relevant_old_records_and_recent_records():
    session = make_agentic_session(max_evidence_records=3, evidence_memory_turn_window=2)
    session.evidence_memory = [
        _memory_test_record(company_name="Microsoft Corp.", doc_id="old-unrelated", page=1, turn_index=0, metrics=["cash flow"]),
        _memory_test_record(company_name="Apple Inc.", doc_id="old-relevant", page=2, turn_index=0, years=["2023"], metrics=["revenue"]),
        _memory_test_record(company_name="Microsoft Corp.", doc_id="recent-1", page=3, turn_index=5, metrics=["margin"]),
        _memory_test_record(company_name="ACRES Commercial Realty Corp.", doc_id="recent-2", page=4, turn_index=6, metrics=["assets"]),
        _memory_test_record(company_name="Apple Inc.", doc_id="recent-relevant", page=5, turn_index=6, years=["2023"], metrics=["revenue"]),
    ]
    intent = SimpleNamespace(companies=["Apple Inc."], years=["2023"], metrics=["revenue"])

    session._prune_evidence_memory(intent)

    doc_ids = {record.citation.doc_id for record in session.evidence_memory}
    assert len(session.evidence_memory) == 3
    assert "old-relevant" in doc_ids
    assert "recent-relevant" in doc_ids
    assert "old-unrelated" not in doc_ids


def test_research_memory_completes_light_metric_follow_up_across_sessions(tmp_path):
    checkpoint_path = tmp_path / "checkpoints.sqlite3"
    thread_id = "acres-thread"
    first_session = make_agentic_session(
        checkpoint_db_path=checkpoint_path,
        thread_id=thread_id,
        retriever=SequencedRetriever(["ACRES reported total revenues in 2022 and 2021."]),
    )
    first_session.ask("Compare ACRES Commercial Realty Corp. 2022 and 2021 total revenues.")

    api = RewritingAPI()
    retriever = SequencedRetriever(["ACRES reported operating income in 2022 and 2021."])
    second_session = make_agentic_session(
        api=api,
        checkpoint_db_path=checkpoint_path,
        thread_id=thread_id,
        retriever=retriever,
        rewriter_model="light-test-model",
    )

    answer = second_session.ask("What about operating income?")

    assert answer.companies == ["ACRES Commercial Realty Corp."]
    assert api.rewrite_calls[0]["resolved_question"] == (
        "Analyze ACRES Commercial Realty Corp. operating income in 2022 and 2021."
    )
    assert "What about operating income?" not in api.rewrite_calls[0]["resolved_question"]
    assert any(
        call["company_name"] == "ACRES Commercial Realty Corp."
        and "operating income" in call["query"]
        for call in retriever.calls
    )
    synthesis_context = api.answer_calls[-1][1]
    assert "Selected evidence:" in synthesis_context
    assert "Recent conversation" not in synthesis_context
    assert "last_answer_summary" not in synthesis_context


def test_planner_payload_uses_planner_context_only():
    api = PlannerPayloadAPI()
    session = make_agentic_session(api=api, planner_model="planner-test-model")

    state = PlannerAgent(session).plan("What was Apple Inc. revenue in 2023?")

    assert state.focused_companies == ["Apple Inc."]
    assert api.planner_calls[0]["model"] == "planner-test-model"
    assert api.planner_calls[0]["payload_keys"] == {
        "latest_user_question",
        "research_memory",
        "known_companies",
        "recent_turn_summaries",
    }
    assert api.planner_calls[0]["latest_user_question"] == "What was Apple Inc. revenue in 2023?"
    assert "state" not in api.planner_calls[0]["payload_keys"]
    assert "conversation_summary" not in api.planner_calls[0]["payload_keys"]


def test_agentic_follow_up_inherits_company_context():
    retriever = SequencedRetriever(
        [
            "Apple Inc. reported revenue growth in 2023.",
            "Apple Inc. reported operating income in 2023.",
        ]
    )
    session = make_agentic_session(retriever=retriever)

    session.ask("What was Apple Inc. revenue in 2023?")
    answer = session.ask("What about operating income?")

    assert answer.companies == ["Apple Inc."]
    assert retriever.calls[-1]["company_name"] == "Apple Inc."
    assert "operating income" in retriever.calls[-1]["query"]


def test_agentic_follow_up_recovers_when_llm_returns_clarify():
    retriever = SequencedRetriever(
        [
            "Apple Inc. reported revenue growth in 2023.",
            "Apple Inc. reported operating income in 2023.",
        ]
    )
    session = make_agentic_session(api=ClarifyingFollowUpAPI(), retriever=retriever)

    session.ask("What was Apple Inc. revenue in 2023?")
    answer = session.ask("What about operating income?")

    assert answer.companies == ["Apple Inc."]
    assert "company name" not in answer.answer
    assert retriever.calls[-1]["company_name"] == "Apple Inc."
    assert "operating income" in retriever.calls[-1]["query"]
    assert "Recovered follow-up target" in answer.trace[0].notes


def test_agentic_summary_uses_memory_without_retrieval():
    retriever = SequencedRetriever(["Apple Inc. reported revenue growth in 2023."])
    session = make_agentic_session(retriever=retriever)

    session.ask("What was Apple Inc. revenue in 2023?")
    calls_after_first_turn = len(retriever.calls)
    answer = session.ask("总结一下")

    assert len(retriever.calls) == calls_after_first_turn
    assert any(step.step == "reuse_evidence" for step in answer.trace)
    assert any(step.step == "retrieve_more" and "Skipped retrieval" in step.notes for step in answer.trace)


def test_query_rewriter_uses_light_model_when_available():
    api = RewritingAPI()
    retriever = SequencedRetriever(["Apple Inc. reported revenue growth in 2023."])
    session = make_agentic_session(api=api, retriever=retriever, rewriter_model="light-test-model")

    session.ask("What was Apple Inc. revenue in 2023?")

    assert api.rewrite_calls
    assert api.rewrite_calls[0]["model"] == "light-test-model"
    assert api.rewrite_calls[0]["payload_keys"] == {
        "resolved_question",
        "required_slots",
        "focused_companies",
        "years",
        "metrics",
        "missing_slots",
        "recent_evidence_refs",
    }
    assert api.rewrite_calls[0]["focused_companies"] == ["Apple Inc."]
    assert "memory_context" not in api.rewrite_calls[0]["payload_keys"]
    assert "last_answer_summary" not in api.rewrite_calls[0]["payload_keys"]


def test_rewriter_missing_slot_payload_keeps_missing_slots_only():
    api = RewritingAPI()
    session = make_agentic_session(api=api, rewriter_model="light-test-model")
    slot = EvidenceSlot(
        id="slot_margin",
        description="Apple Inc.: gross margin guidance",
        company_name="Apple Inc.",
        query_terms=["gross margin", "guidance"],
    )
    state = AgentState(
        user_question="test",
        resolved_question="What was Apple Inc. gross margin guidance in 2023?",
        focused_companies=["Apple Inc."],
        years=["2023"],
        metrics=["gross margin"],
        required_slots=[slot],
        sufficiency=SufficiencyResult(
            is_sufficient=False,
            missing_slots=["slot_margin"],
            next_queries=["Apple Inc. gross margin guidance outlook 2023"],
        ),
    )

    QueryRewriterAgent(session).rewrite_missing(state)

    assert api.rewrite_calls[0]["missing_slots"] == ["slot_margin"]
    assert api.rewrite_calls[0]["payload_keys"] == {
        "resolved_question",
        "required_slots",
        "focused_companies",
        "years",
        "metrics",
        "missing_slots",
        "recent_evidence_refs",
    }
    assert "next_queries" not in api.rewrite_calls[0]["payload_keys"]


def test_sca_payload_uses_only_slots_evidence_ledger_and_loop_count():
    api = GatePlanningAPI()
    session = make_agentic_session(api=api, gate_model="gate-test-model")
    slot = EvidenceSlot(
        id="slot_revenue",
        description="Apple Inc.: revenue evidence",
        company_name="Apple Inc.",
        query_terms=["revenue"],
    )
    state = AgentState(
        user_question="test",
        resolved_question="What was Apple Inc. revenue in 2023?",
        required_slots=[slot],
        evidence=[
            EvidenceItem(
                slot_ids=["slot_revenue"],
                company_name="Apple Inc.",
                query="Apple Inc. revenue 2023",
                result={
                    "doc_id": "apple-doc",
                    "page": 10,
                    "text": "Apple Inc. reported revenue in 2023 with enough context.",
                },
                citation=SimpleNamespace(page=10, doc_id="apple-doc"),
            )
        ],
        loop_count=1,
    )

    result = SufficientContextAgent(session).judge(state)

    assert result.is_sufficient
    assert api.gate_calls[0]["model"] == "gate-test-model"
    assert api.gate_calls[0]["payload_keys"] == {
        "required_slots",
        "evidence_ledger",
        "loop_count",
    }
    assert "question" not in api.gate_calls[0]["payload_keys"]
    assert "conversation_summary" not in api.gate_calls[0]["payload_keys"]


def test_synthesis_context_excludes_recent_conversation_and_memory_summary():
    api = AgenticFakeAPI()
    retriever = SequencedRetriever(
        [
            "Apple Inc. reported revenue growth in 2023.",
            "Apple Inc. reported operating income in 2023.",
        ]
    )
    session = make_agentic_session(api=api, retriever=retriever)

    session.ask("What was Apple Inc. revenue in 2023?")
    session.ask("What was Apple Inc. operating income in 2023?")

    second_context = api.answer_calls[-1][1]
    assert "Selected evidence:" in second_context
    assert "Recent conversation" not in second_context
    assert "conversation_summary" not in second_context
    assert "last_answer_summary" not in second_context
    assert "operating income" in second_context


def test_legacy_research_session_can_be_used_when_agentic_mode_is_disabled():
    session = make_agentic_session(agentic_mode=False)

    answer = session.ask("What was Apple Inc. revenue in 2023?")

    assert answer.answer == "Answer for: What was Apple Inc. revenue in 2023?"
    assert "agent_plan" not in {step.step for step in answer.trace}
    assert {"resolve_intent", "plan_queries", "retrieve", "answer"} <= {step.step for step in answer.trace}


def test_missing_slot_triggers_second_rewrite():
    retriever = SequencedRetriever(
        [
            "The CEO discussed AI demand and supply chain costs.",
            "The CEO discussed AI demand and supply chain costs again.",
            "The company provided gross margin guidance in its outlook section.",
        ]
    )
    session = make_agentic_session(retriever=retriever, max_agent_loops=2)

    events = list(session.ask_stream("What was Apple Inc. gross margin guidance in 2023?"))

    assert len(retriever.calls) == 2
    assert [event["event"] for event in events].count("rewrite") == 2
    assert any(event["event"] == "gate" and not event["is_sufficient"] for event in events)
    assert any("outlook" in call["query"].lower() for call in retriever.calls[1:])


def test_gate_loops_before_synthesis_when_context_is_insufficient():
    retriever = SequencedRetriever(
        [
            "The CEO discussed AI demand and supply chain costs.",
            "The CEO discussed AI demand and supply chain costs again.",
            "The outlook section gave gross margin guidance.",
        ]
    )
    session = make_agentic_session(retriever=retriever, max_agent_loops=2)

    events = list(session.ask_stream("What was Apple Inc. gross margin guidance in 2023?"))
    first_insufficient_gate = next(
        index for index, event in enumerate(events) if event["event"] == "gate" and not event["is_sufficient"]
    )
    next_events = [event["event"] for event in events[first_insufficient_gate + 1 : first_insufficient_gate + 3]]

    assert "rewrite" in next_events
    assert "delta" not in next_events


def test_rag_toolbox_runs_research_pipeline_and_metadata_in_parallel(monkeypatch):
    session = make_agentic_session(max_parallel_searches=4)
    toolbox = RagAgent(session)

    def slow_empty(_query):
        time.sleep(0.15)
        return []

    monkeypatch.setattr(toolbox, "_retrieve_hybrid_research_context", slow_empty)
    monkeypatch.setattr(toolbox, "_retrieve_document_scope_catalog", slow_empty)

    start = time.perf_counter()
    items, stats = toolbox.execute_queries(
        AgentState(user_question="test"),
        [SearchQuery(id="q1", company_name="Apple Inc.", query="revenue")],
    )
    elapsed = time.perf_counter() - start

    assert items == []
    assert {stat.corpus for stat in stats} == set(RagAgent.CORPORA)
    assert all(stat.status == "ok" for stat in stats)
    assert elapsed < 0.3


def test_rag_agent_uses_fixed_pipeline_without_retrieval_planning(monkeypatch):
    api = RagPlanningAPI()
    session = make_agentic_session(api=api, rag_model="light-rag-model", max_parallel_searches=4)
    agent = RagAgent(session)
    called_corpora = []

    def record_empty(corpus):
        def retrieve(_query):
            called_corpora.append(corpus)
            return []

        return retrieve

    monkeypatch.setattr(agent, "_retrieve_hybrid_research_context", record_empty("hybrid_retrieval"))
    monkeypatch.setattr(agent, "_retrieve_document_scope_catalog", record_empty("document_scope_catalog"))

    items, stats = agent.execute_queries(
        AgentState(user_question="test", resolved_question="test"),
        [SearchQuery(id="q1", company_name="Apple Inc.", query="Apple Inc. revenue")],
    )

    assert items == []
    assert api.plan_calls == []
    assert set(called_corpora) == {"hybrid_retrieval", "document_scope_catalog"}
    assert {stat.corpus for stat in stats} == {"hybrid_retrieval", "document_scope_catalog"}


def test_evidence_reducer_dedupes_and_limits_by_slot():
    citation = SimpleNamespace(page=1, doc_id="doc-1")
    duplicate_text = "Apple Inc. reported revenue growth with enough detail for evidence."
    items = [
        EvidenceItem(
            slot_ids=["slot_1"],
            company_name="Apple Inc.",
            query="revenue",
            result={"doc_id": "doc-1", "page": 1, "text": duplicate_text, "retrieval_score": 0.1},
            citation=citation,
            corpus="dense_vector_chunks",
            score=0.1,
        ),
        EvidenceItem(
            slot_ids=["slot_1"],
            company_name="Apple Inc.",
            query="revenue",
            result={"doc_id": "doc-1", "page": 1, "text": duplicate_text, "retrieval_score": 0.9},
            citation=citation,
            corpus="parent_page_context",
            score=0.9,
        ),
        EvidenceItem(
            slot_ids=["slot_1"],
            company_name="Apple Inc.",
            query="revenue",
            result={"doc_id": "doc-2", "page": 2, "text": "short"},
            citation=SimpleNamespace(page=2, doc_id="doc-2"),
            corpus="dense_vector_chunks",
            score=1.0,
        ),
    ]

    reduced = evidence_reducer([], items, max_per_slot=1, max_total=10)

    assert len(reduced) == 1
    assert reduced[0].score == 0.9
    assert reduced[0].corpus == "parent_page_context"


def test_loop_limit_outputs_conservative_answer():
    retriever = SequencedRetriever(["The CEO discussed AI demand and supply chain costs."])
    session = make_agentic_session(retriever=retriever, max_agent_loops=1)

    answer = session.ask("What was Apple Inc. gross margin guidance in 2023?")

    assert answer.answer.startswith("CONSERVATIVE:")
    assert any(step.step == "synthesize_answer" for step in answer.trace)


def test_ask_stream_endpoint_returns_agent_events(monkeypatch):
    import src.api.web_app as web_app

    session = make_agentic_session(
        retriever=SequencedRetriever(["Apple Inc. reported revenue growth in 2023."])
    )

    def fake_get_session(session_id, config):
        return "test-session", session

    monkeypatch.setattr(web_app, "_get_session", fake_get_session)
    client = TestClient(web_app.app)

    with client.stream("POST", "/api/ask/stream", json={"question": "What was Apple Inc. revenue in 2023?"}) as response:
        events = [json.loads(line) for line in response.iter_lines() if line]

    event_names = {event["event"] for event in events}
    assert response.status_code == 200
    assert {"plan", "tool", "gate", "delta", "done"} <= event_names
    assert events[-1]["payload"]["session_id"] == "test-session"
