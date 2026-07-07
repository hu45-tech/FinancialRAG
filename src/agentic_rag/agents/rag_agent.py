from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
from typing import Any, Callable

from src.agentic_rag.runtime import AgentRuntime
from src.agentic_rag.state import AgentState, CorpusName, EvidenceItem, RetrievalStat, SearchQuery


class RagAgent:
    CORPORA: tuple[CorpusName, ...] = (
        "hybrid_retrieval",
        "document_scope_catalog",
    )

    def __init__(self, runtime: AgentRuntime | Any):
        self.runtime = runtime if isinstance(runtime, AgentRuntime) else AgentRuntime(runtime)
        self.session = self.runtime.session

    def execute_queries(self, state: AgentState, queries: list[SearchQuery]) -> tuple[list[EvidenceItem], list[RetrievalStat]]:
        jobs: list[tuple[SearchQuery, CorpusName, Callable[[SearchQuery], list[dict[str, Any]]]]] = []
        for query in queries:
            jobs.append((query, "hybrid_retrieval", self._retrieve_hybrid_research_context))
            jobs.append((query, "document_scope_catalog", self._retrieve_document_scope_catalog))

        if not jobs:
            return [], []

        max_workers = max(1, min(self.session.config.max_parallel_searches, len(jobs)))
        evidence_items: list[EvidenceItem] = []
        stats: list[RetrievalStat] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_job = {
                executor.submit(retriever, query): (query, corpus)
                for query, corpus, retriever in jobs
            }
            for future in concurrent.futures.as_completed(future_to_job):
                query, corpus = future_to_job[future]
                try:
                    results = future.result()
                    status = "ok"
                    message = ""
                except FileNotFoundError as err:
                    results = []
                    status = "skipped"
                    message = str(err)
                except Exception as err:
                    results = []
                    status = "error"
                    message = str(err)

                stats.append(
                    RetrievalStat(
                        query=query.query,
                        company_name=query.company_name,
                        corpus=corpus,
                        status=status,
                        hit_count=len(results),
                        message=message,
                        loop_count=state.loop_count + 1,
                    )
                )
                evidence_items.extend(self._items_from_results(query, corpus, results))

        return evidence_items, stats

    def _query_key(self, query: SearchQuery) -> str:
        return query.id or f"{query.company_name}:{query.query}"

    def _retrieve_hybrid_research_context(self, query: SearchQuery) -> list[dict[str, Any]]:
        if query.retrieval_mode == "full_context":
            return self.session._get_vector_retriever().retrieve_all(query.company_name)
        return self.session._retrieve(company_name=query.company_name, query=query.query)

    def _retrieve_document_scope_catalog(self, query: SearchQuery) -> list[dict[str, Any]]:
        document = self._load_document(query.company_name)
        metainfo = document.get("metainfo", {})
        pages = document.get("content", {}).get("pages", [])
        first_page = pages[0].get("page", 1) if pages else 1
        doc_id = str(metainfo.get("sha1_name") or metainfo.get("sha1") or "")
        fields = {
            "company_name": metainfo.get("company_name", query.company_name),
            "report_type": metainfo.get("report_type", ""),
            "period": metainfo.get("period", ""),
            "year": metainfo.get("year", ""),
            "currency": metainfo.get("currency", ""),
            "source_file": metainfo.get("source_file", ""),
        }
        text = "Document metadata: " + ", ".join(
            f"{key}={value}" for key, value in fields.items() if value
        )
        return [
            {
                "doc_id": doc_id,
                "page": first_page,
                "text": text,
                "retrieval_score": 0.15,
                "retriever": "document_scope_catalog",
            }
        ]

    def _items_from_results(
        self,
        query: SearchQuery,
        corpus: str,
        results: list[dict[str, Any]],
    ) -> list[EvidenceItem]:
        citations = self.session._citations_from_results(query.company_name, results)
        citations_by_key = {(citation.doc_id, citation.page): citation for citation in citations}
        items: list[EvidenceItem] = []
        for result in results:
            citation = citations_by_key.get((result.get("doc_id", ""), result.get("page")))
            if citation is None:
                continue
            score = self._score(result)
            items.append(
                EvidenceItem(
                    slot_ids=query.slot_ids,
                    company_name=query.company_name,
                    query=query.query,
                    result=dict(result),
                    citation=citation,
                    corpus=corpus,
                    score=score,
                )
            )
        return items

    def _load_document(self, company_name: str) -> dict[str, Any]:
        documents_dir = Path(self.session.config.documents_dir)
        if not documents_dir.exists():
            raise FileNotFoundError(f"Documents directory is missing: {documents_dir}")
        for path in documents_dir.glob("*.json"):
            with open(path, "r", encoding="utf-8") as f:
                document = json.load(f)
            if document.get("metainfo", {}).get("company_name") == company_name:
                return document
        raise FileNotFoundError(f"No report found with '{company_name}' company name.")

    @staticmethod
    def _score(result: dict[str, Any]) -> float:
        for key in ("retrieval_score", "distance", "raw_score"):
            try:
                return float(result.get(key))
            except (TypeError, ValueError):
                continue
        return 0.0
