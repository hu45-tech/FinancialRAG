from pathlib import Path

import pandas as pd

from src.rag.research_session import ResearchConfig, ResearchSession


class E2EAPI:
    def __init__(self):
        self.answer_calls = []

    def resolve_research_intent(self, message, state, conversation, known_companies, model):
        if "ACRES" in message and "revenue" in message.lower():
            return {
                "resolved_question": "Compare ACRES Commercial Realty Corp. revenue in 2022 and 2021.",
                "intent_type": "compare",
                "companies": ["ACRES Commercial Realty Corp."],
                "years": ["2022", "2021"],
                "metrics": ["revenue"],
                "needs_retrieval": True,
                "answer_style": "compare",
                "notes": "Resolved ACRES revenue question.",
            }
        return {
            "resolved_question": message,
            "intent_type": "clarify",
            "companies": [],
            "years": [],
            "metrics": ["operating income"] if "operating income" in message.lower() else [],
            "needs_retrieval": False,
            "answer_style": "clarify",
            "notes": "Latest message needs prior ResearchMemory.",
        }

    def get_research_answer_from_context(self, question, rag_context, model):
        self.answer_calls.append((question, rag_context, model))
        if "operating income" in question.lower():
            return "Q2 answer from current operating income evidence."
        return "Q1_SUMMARY_SHOULD_NOT_APPEAR_IN_Q2_CONTEXT"


class QueryAwareRetriever:
    def __init__(self):
        self.calls = []

    def retrieve_by_company_name(self, company_name, query, top_n, return_parent_pages):
        self.calls.append(
            {
                "company_name": company_name,
                "query": query,
                "top_n": top_n,
                "return_parent_pages": return_parent_pages,
            }
        )
        if "operating income" in query.lower():
            text = "Q2_OPERATING_INCOME_EVIDENCE: ACRES operating income details for 2022 and 2021."
            page = 22
        else:
            text = "Q1_REVENUE_EVIDENCE_SHOULD_NOT_APPEAR_IN_Q2_CONTEXT: ACRES revenues for 2022 and 2021."
            page = 11
        return [
            {
                "doc_id": "acres-doc",
                "page": page,
                "text": text,
                "retrieval_score": 0.9,
                "distance": 0.9,
            }
        ]


def make_session(tmp_path, thread_id, api=None, retriever=None):
    session = ResearchSession(
        config=ResearchConfig(
            root_path=Path("unused"),
            subset_path=Path("missing-subset.csv"),
            answering_model="test-model",
            checkpoint_db_path=tmp_path / "checkpoints.sqlite3",
            thread_id=thread_id,
            top_n_retrieval=3,
        ),
        api_processor=api or E2EAPI(),
        vector_retriever=retriever or QueryAwareRetriever(),
    )
    session._companies_df = pd.DataFrame(
        [{"company_name": "ACRES Commercial Realty Corp.", "sha1": "acres-sha1"}]
    )
    return session


def test_acres_follow_up_uses_memory_without_leaking_old_summary_or_evidence(tmp_path):
    thread_id = "acres-memory-e2e"
    first_api = E2EAPI()
    first_session = make_session(tmp_path, thread_id, api=first_api)

    first_session.ask("Compare ACRES 2022 and 2021 revenues.")
    memory = first_session.load_checkpoint_research_memory()

    # 1. Q1 writes structured short-term memory.
    assert memory.focused_companies == ["ACRES Commercial Realty Corp."]
    assert memory.years == ["2022", "2021"]
    assert memory.metrics == ["revenue"]
    assert memory.last_answer_summary == "Q1_SUMMARY_SHOULD_NOT_APPEAR_IN_Q2_CONTEXT"
    assert memory.recent_evidence_refs

    second_api = E2EAPI()
    second_retriever = QueryAwareRetriever()
    second_session = make_session(
        tmp_path,
        thread_id,
        api=second_api,
        retriever=second_retriever,
    )

    # 2. Q2 can restore memory with the same thread_id before planning.
    restored_memory = second_session.load_checkpoint_research_memory()
    assert restored_memory.focused_companies == ["ACRES Commercial Realty Corp."]
    assert restored_memory.years == ["2022", "2021"]
    assert restored_memory.metrics == ["revenue"]

    answer = second_session.ask("What about operating income?")
    q2_question, q2_context, _model = second_api.answer_calls[-1]

    assert answer.companies == ["ACRES Commercial Realty Corp."]
    # 3. Q2 resolved_question is completed from ResearchMemory.
    assert q2_question == "Analyze ACRES Commercial Realty Corp. operating income in 2022 and 2021."
    assert "ACRES Commercial Realty Corp." in q2_question
    assert "2022" in q2_question
    assert "2021" in q2_question
    assert "operating income" in q2_question

    # 4. The Rewriter query used for retrieval is self-contained.
    q2_queries = [call["query"] for call in second_retriever.calls]
    assert any(
        "ACRES Commercial Realty Corp." in query
        and "2022" in query
        and "2021" in query
        and "operating income" in query
        for query in q2_queries
    )

    # 5. Synthesis only sees current-round evidence, not old memory artifacts.
    assert "Q2_OPERATING_INCOME_EVIDENCE" in q2_context
    assert "Q1_SUMMARY_SHOULD_NOT_APPEAR_IN_Q2_CONTEXT" not in q2_context
    assert "Q1_REVENUE_EVIDENCE_SHOULD_NOT_APPEAR_IN_Q2_CONTEXT" not in q2_context
    assert "Recent conversation" not in q2_context
    assert "last_answer_summary" not in q2_context
