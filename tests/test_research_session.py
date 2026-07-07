from pathlib import Path

import pandas as pd

from main import cli
from src.indexing.pipeline import Pipeline
from src.rag.research_session import ResearchConfig, ResearchSession


class FakeAPIProcessor:
    def __init__(self):
        self.rephrased_calls = []
        self.answer_calls = []

    def get_rephrased_questions(self, original_question, companies):
        self.rephrased_calls.append((original_question, companies))
        return {company: f"{original_question} for {company}" for company in companies}

    def get_research_answer_from_context(self, question, rag_context, model):
        self.answer_calls.append((question, rag_context, model))
        return f"Answer for: {question}"


class FakeVectorRetriever:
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
        return [
            {
                "doc_id": f"{company_name}-doc",
                "page": 12,
                "text": f"{company_name} reported revenue on this page.",
                "retrieval_score": 0.9,
                "distance": 0.9,
            }
        ]


def make_session(api=None, retriever=None):
    session = ResearchSession(
        config=ResearchConfig(
            root_path=Path("unused"),
            subset_path=Path("missing-subset.csv"),
            answering_model="test-model",
            retrieval_mode="vector",
            llm_reranking=False,
            top_n_retrieval=3,
        ),
        api_processor=api or FakeAPIProcessor(),
        vector_retriever=retriever or FakeVectorRetriever(),
    )
    session._companies_df = pd.DataFrame(
        [
            {"company_name": "Apple Inc.", "sha1": "apple-sha1"},
            {"company_name": "Microsoft Corp.", "sha1": "microsoft-sha1"},
        ]
    )
    return session


def test_research_config_defaults_to_hybrid_rerank_parent_pages():
    config = ResearchConfig(root_path=Path("unused"), subset_path=Path("missing-subset.csv"))

    assert config.retrieval_mode == "hybrid"
    assert config.llm_reranking is True
    assert config.parent_document_retrieval is True


def test_single_company_question_returns_structured_research_answer():
    session = make_session()

    answer = session.ask("What was Apple Inc. revenue in 2023?")

    assert answer.answer == "Answer for: What was Apple Inc. revenue in 2023?"
    assert answer.companies == ["Apple Inc."]
    assert answer.citations[0].company_name == "Apple Inc."
    assert answer.citations[0].pdf_sha1 == "apple-sha1"
    assert answer.citations[0].page == 12
    assert answer.trace[0].step == "resolve_intent"
    assert {step.step for step in answer.trace} >= {"retrieve", "answer"}
    assert answer.follow_up_context["companies"] == ["Apple Inc."]
    assert answer.follow_up_context["years"] == ["2023"]
    assert answer.follow_up_context["metrics"] == ["revenue"]


def test_multi_company_question_rephrases_and_researches_each_company():
    api = FakeAPIProcessor()
    retriever = FakeVectorRetriever()
    session = make_session(api=api, retriever=retriever)

    answer = session.ask("Compare Apple Inc. and Microsoft Corp. revenue in 2023.")

    assert api.rephrased_calls == [
        ("Compare Apple Inc. and Microsoft Corp. revenue in 2023.", ["Microsoft Corp.", "Apple Inc."])
    ]
    assert {call["company_name"] for call in retriever.calls} == {"Microsoft Corp.", "Apple Inc."}
    assert len(retriever.calls) == 2
    for company in ["Microsoft Corp.", "Apple Inc."]:
        company_calls = [call for call in retriever.calls if call["company_name"] == company]
        assert {call["return_parent_pages"] for call in company_calls} == {True}
    assert answer.companies == ["Microsoft Corp.", "Apple Inc."]
    assert {citation.company_name for citation in answer.citations} == {"Apple Inc.", "Microsoft Corp."}
    assert any(step.step == "synthesize_answer" for step in answer.trace)


def test_follow_up_question_uses_previous_company_context():
    retriever = FakeVectorRetriever()
    session = make_session(retriever=retriever)

    session.ask("What was Apple Inc. revenue in 2023?")
    follow_up = session.ask("What about operating income?")

    assert follow_up.companies == ["Apple Inc."]
    assert retriever.calls[-1]["company_name"] == "Apple Inc."
    assert "operating income" in retriever.calls[-1]["query"]
    assert follow_up.follow_up_context["metrics"] == ["operating income"]


def test_follow_up_can_swap_company_and_keep_metric_and_year():
    retriever = FakeVectorRetriever()
    session = make_session(retriever=retriever)

    session.ask("What was Apple Inc. revenue in 2023?")
    follow_up = session.ask("What about Microsoft Corp.?")

    assert follow_up.companies == ["Microsoft Corp."]
    assert retriever.calls[-1]["company_name"] == "Microsoft Corp."
    assert "2023" in retriever.calls[-1]["query"]
    assert "revenue" in retriever.calls[-1]["query"]


def test_follow_up_can_swap_year_and_keep_company_and_metric():
    retriever = FakeVectorRetriever()
    session = make_session(retriever=retriever)

    session.ask("What was Apple Inc. revenue in 2023?")
    follow_up = session.ask("What about 2022?")

    assert follow_up.companies == ["Apple Inc."]
    assert retriever.calls[-1]["company_name"] == "Apple Inc."
    assert "2022" in retriever.calls[-1]["query"]
    assert "revenue" in retriever.calls[-1]["query"]


def test_explain_follow_up_reuses_prior_evidence_and_retrieves_more():
    retriever = FakeVectorRetriever()
    session = make_session(retriever=retriever)

    session.ask("Compare Apple Inc. and Microsoft Corp. revenue in 2023.")
    calls_after_compare = len(retriever.calls)
    answer = session.ask("Why was there a difference?")

    assert len(retriever.calls) > calls_after_compare
    assert any(step.step == "retrieve" and "Parallel RAG" in step.notes for step in answer.trace)
    assert answer.companies == ["Microsoft Corp.", "Apple Inc."]


def test_metric_expansion_keeps_comparison_set():
    retriever = FakeVectorRetriever()
    session = make_session(retriever=retriever)

    session.ask("Compare Apple Inc. and Microsoft Corp. revenue in 2023.")
    answer = session.ask("Compare margin too.")

    assert answer.companies == ["Microsoft Corp.", "Apple Inc."]
    latest_calls = retriever.calls[-4:]
    assert {call["company_name"] for call in latest_calls} == {"Microsoft Corp.", "Apple Inc."}
    assert all("margin" in call["query"] for call in latest_calls)


def test_summary_follow_up_reuses_evidence_without_retrieval():
    retriever = FakeVectorRetriever()
    session = make_session(retriever=retriever)

    session.ask("What was Apple Inc. revenue in 2023?")
    calls_after_first_turn = len(retriever.calls)
    answer = session.ask("Can you summarize?")

    assert len(retriever.calls) == calls_after_first_turn
    assert any(step.step == "reuse_evidence" for step in answer.trace)
    assert any(step.step == "retrieve_more" and "Skipped retrieval" in step.notes for step in answer.trace)


def test_question_without_company_or_context_returns_clarification():
    session = make_session()

    answer = session.ask("What was revenue in 2023?")

    assert "company name" in answer.answer
    assert answer.citations == []
    assert answer.companies == []


def test_process_questions_cli_is_removed_but_preprocessing_commands_remain():
    assert "process-questions" not in cli.commands
    assert "parse-pdfs" in cli.commands
    assert "serialize-tables" in cli.commands
    assert "process-reports" in cli.commands
    assert not hasattr(Pipeline, "process_questions")
