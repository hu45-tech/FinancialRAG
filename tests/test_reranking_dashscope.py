from src.rag.reranking import LLMReranker


class FakeDashScopeProcessor:
    def __init__(self):
        self.calls = []

    def send_message(
        self,
        model,
        temperature,
        system_content,
        human_content,
        is_structured,
        response_format,
    ):
        self.calls.append(
            {
                "model": model,
                "temperature": temperature,
                "system_content": system_content,
                "human_content": human_content,
                "is_structured": is_structured,
                "response_format": response_format,
            }
        )
        if hasattr(response_format, "model_fields") and "block_rankings" in response_format.model_fields:
            return {
                "block_rankings": [
                    {"reasoning": "direct answer", "relevance_score": 0.9},
                    {"reasoning": "weak background", "relevance_score": 0.2},
                ]
            }
        return {"reasoning": "direct answer", "relevance_score": 0.9}


def test_llm_reranker_uses_dashscope_model_for_single_block():
    processor = FakeDashScopeProcessor()
    reranker = LLMReranker(processor=processor)

    rank = reranker.get_rank_for_single_block("revenue growth", "Revenue increased by 10%.")

    assert rank["relevance_score"] == 0.9
    assert processor.calls[0]["model"] == "qwen3.6-plus"
    assert processor.calls[0]["temperature"] == 0
    assert processor.calls[0]["is_structured"] is True


def test_llm_reranker_combines_multiple_block_scores():
    processor = FakeDashScopeProcessor()
    reranker = LLMReranker(processor=processor)
    documents = [
        {"page": 1, "text": "Revenue increased by 10%.", "retrieval_score": 0.4},
        {"page": 2, "text": "Office locations.", "retrieval_score": 0.8},
    ]

    reranked = reranker.rerank_documents(
        query="revenue growth",
        documents=documents,
        documents_batch_size=2,
        llm_weight=0.7,
    )

    assert [doc["page"] for doc in reranked] == [1, 2]
    assert reranked[0]["relevance_score"] == 0.9
    assert reranked[0]["combined_score"] == 0.75
    assert processor.calls[0]["model"] == "qwen3.6-plus"
