from __future__ import annotations

import uuid
import json
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.rag.research_session import ResearchConfig, ResearchSession
from src.rag.retrieval import HybridRetriever, VectorRetriever


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = ROOT_DIR / "data" / "erc2_set"
DEFAULT_VECTOR_DB_DIR = DEFAULT_DATASET_ROOT / "databases" / "vector_dbs_bge_m3_colab"
DEFAULT_DOCUMENTS_DIR = DEFAULT_DATASET_ROOT / "databases" / "chunked_reports"
DEFAULT_BM25_DB_DIR = DEFAULT_DATASET_ROOT / "databases" / "bm25_dbs"
DEFAULT_SUBSET_PATH = DEFAULT_DATASET_ROOT / "subset.csv"

load_dotenv(ROOT_DIR / ".env")

app = FastAPI(title="FinancialRAG Workbench", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    session_id: Optional[str] = None
    retrieval_mode: Literal["vector", "hybrid"] = "hybrid"
    parent_document_retrieval: bool = True
    llm_reranking: bool = True
    top_n_retrieval: int = Field(default=5, ge=1, le=20)
    dense_top_k: int = Field(default=12, ge=1, le=50)
    bm25_top_k: int = Field(default=12, ge=1, le=50)
    hybrid_fusion_top_k: int = Field(default=20, ge=1, le=80)
    llm_reranking_sample_size: int = Field(default=30, ge=1, le=80)
    agentic_mode: bool = True
    max_agent_loops: int = Field(default=3, ge=1, le=8)
    max_queries_per_loop: int = Field(default=5, ge=1, le=12)
    max_parallel_searches: int = Field(default=8, ge=1, le=32)

class RetrieveRequest(BaseModel):
    company_name: str
    query: str
    retrieval_mode: Literal["vector", "hybrid"] = "hybrid"
    parent_document_retrieval: bool = True
    llm_reranking: bool = True
    top_n: int = Field(default=5, ge=1, le=20)


_sessions: dict[str, tuple[ResearchConfig, ResearchSession]] = {}


def _to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    return value


def _build_config(request: AskRequest) -> ResearchConfig:
    defaults = ResearchConfig()
    return ResearchConfig(
        root_path=DEFAULT_DATASET_ROOT,
        documents_dir=DEFAULT_DOCUMENTS_DIR,
        vector_db_dir=DEFAULT_VECTOR_DB_DIR,
        bm25_db_dir=DEFAULT_BM25_DB_DIR,
        subset_path=DEFAULT_SUBSET_PATH,
        api_provider=defaults.api_provider,
        answering_model=defaults.answering_model,
        retrieval_mode=request.retrieval_mode,
        parent_document_retrieval=request.parent_document_retrieval,
        llm_reranking=request.llm_reranking,
        top_n_retrieval=request.top_n_retrieval,
        dense_top_k=request.dense_top_k,
        bm25_top_k=request.bm25_top_k,
        hybrid_fusion_top_k=request.hybrid_fusion_top_k,
        llm_reranking_sample_size=request.llm_reranking_sample_size,
        agentic_mode=request.agentic_mode,
        max_agent_loops=request.max_agent_loops,
        max_queries_per_loop=request.max_queries_per_loop,
        max_parallel_searches=request.max_parallel_searches,
        planner_model=defaults.planner_model,
        rewriter_model=defaults.rewriter_model,
        rag_model=defaults.rag_model,
        gate_model=defaults.gate_model,
        synthesis_model=defaults.synthesis_model,
        thread_id=request.session_id,
    )


def _config_signature(config: ResearchConfig) -> tuple[Any, ...]:
    return (
        str(config.root_path),
        str(config.documents_dir),
        str(config.vector_db_dir),
        str(config.bm25_db_dir),
        config.retrieval_mode,
        config.parent_document_retrieval,
        config.llm_reranking,
        config.top_n_retrieval,
        config.dense_top_k,
        config.bm25_top_k,
        config.hybrid_fusion_top_k,
        config.llm_reranking_sample_size,
        config.agentic_mode,
        config.max_agent_loops,
        config.max_queries_per_loop,
        config.max_parallel_searches,
        config.api_provider,
        config.answering_model,
        config.planner_model,
        config.rewriter_model,
        config.rag_model,
        config.gate_model,
        config.synthesis_model,
        config.thread_id,
        str(config.checkpoint_db_path),
        config.checkpoint_enabled,
    )


def _get_session(session_id: Optional[str], config: ResearchConfig) -> tuple[str, ResearchSession]:
    if session_id and session_id in _sessions:
        existing_config, session = _sessions[session_id]
        if _config_signature(existing_config) == _config_signature(config):
            return session_id, session

    new_session_id = session_id or str(uuid.uuid4())
    config.thread_id = new_session_id
    session = ResearchSession(config=config)
    _sessions[new_session_id] = (config, session)
    return new_session_id, session


def _load_companies() -> list[dict[str, str]]:
    if not DEFAULT_SUBSET_PATH.exists():
        return []
    df = pd.read_csv(DEFAULT_SUBSET_PATH)
    records = []
    for row in df.to_dict(orient="records"):
        records.append(
            {
                "company_name": str(row.get("company_name", "")),
                "sha1": str(row.get("sha1", "")),
                "currency": str(row.get("currency", "")),
                "sector": str(row.get("sector", "")),
            }
        )
    return records


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    defaults = ResearchConfig()
    return {
        "dataset_root": str(DEFAULT_DATASET_ROOT),
        "documents_dir": str(DEFAULT_DOCUMENTS_DIR),
        "vector_db_dir": str(DEFAULT_VECTOR_DB_DIR),
        "bm25_db_dir": str(DEFAULT_BM25_DB_DIR),
        "subset_path": str(DEFAULT_SUBSET_PATH),
        "answering_provider": defaults.api_provider,
        "answering_model": defaults.answering_model,
        "reranking_model": os.getenv("LLM_RERANKING_MODEL", "qwen3.6-plus"),
        "agentic_mode": True,
        "max_agent_loops": 3,
        "max_queries_per_loop": 5,
        "max_parallel_searches": 8,
        "planner_model": defaults.planner_model,
        "rewriter_model": defaults.rewriter_model,
        "rag_model": defaults.rag_model,
        "gate_model": defaults.gate_model,
        "synthesis_model": defaults.synthesis_model,
        "companies": len(_load_companies()),
        "vector_indexes": len(list(DEFAULT_VECTOR_DB_DIR.glob("*.faiss")))
        if DEFAULT_VECTOR_DB_DIR.exists()
        else 0,
    }


@app.get("/api/companies")
def get_companies() -> dict[str, Any]:
    return {"companies": _load_companies()}


@app.post("/api/ask")
def ask(request: AskRequest) -> dict[str, Any]:
    try:
        config = _build_config(request)
        session_id, session = _get_session(request.session_id, config)
        answer = session.ask(request.question)
        payload = _to_jsonable(answer)
        payload["session_id"] = session_id
        return payload
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err)) from err


def _stream_event(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


@app.post("/api/ask/stream")
def ask_stream(request: AskRequest):
    def generate():
        try:
            config = _build_config(request)
            session_id, session = _get_session(request.session_id, config)
            for event in session.ask_stream(request.question):
                if event.get("event") == "done":
                    payload = _to_jsonable(event["payload"])
                    payload["session_id"] = session_id
                    yield _stream_event({"event": "done", "payload": payload})
                else:
                    yield _stream_event(event)
        except Exception as err:
            yield _stream_event({"event": "error", "message": str(err)})

    return StreamingResponse(generate(), media_type="application/x-ndjson")


@app.post("/api/retrieve")
def retrieve(request: RetrieveRequest) -> dict[str, Any]:
    try:
        if request.retrieval_mode == "hybrid" or request.llm_reranking:
            retriever = HybridRetriever(
                vector_db_dir=DEFAULT_VECTOR_DB_DIR,
                bm25_db_dir=DEFAULT_BM25_DB_DIR,
                documents_dir=DEFAULT_DOCUMENTS_DIR,
            )
            results = retriever.retrieve_by_company_name(
                company_name=request.company_name,
                query=request.query,
                top_n=request.top_n,
                return_parent_pages=request.parent_document_retrieval,
                apply_llm_reranking=request.llm_reranking,
            )
        else:
            retriever = VectorRetriever(
                vector_db_dir=DEFAULT_VECTOR_DB_DIR,
                documents_dir=DEFAULT_DOCUMENTS_DIR,
            )
            results = retriever.retrieve_by_company_name(
                company_name=request.company_name,
                query=request.query,
                top_n=request.top_n,
                return_parent_pages=request.parent_document_retrieval,
            )
        return {"results": results}
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err)) from err


static_dir = ROOT_DIR / "web" / "dist"
if static_dir.exists():
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
