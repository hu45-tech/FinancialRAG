# FinancialRAG

FinancialRAG 是一个面向公司年报和财务报告问答的本地 RAG 工作台。当前主线已经从传统“收到问题后直接检索”升级为 Agentic RAG：系统会先规划证据槽，再改写检索 query、并行检索、审查证据是否充分；证据不足时自动补检索，最后再基于本轮 selected evidence ledger 生成带引用的回答。

当前默认配置：

- 数据集：`data/erc2_set`
- 向量库：`data/erc2_set/databases/vector_dbs_bge_m3`
- Embedding：`BAAI/bge-m3`，1024 维，FAISS `IndexFlatIP`
- 后端：FastAPI
- 前端：React + Vite
- 默认模型配置：通过 `.env` 统一管理

## 目录结构

```text
.
|-- main.py                         # Click CLI 入口
|-- requirements.txt                # Python 依赖
|-- src/
|   |-- agentic_rag/                # Agentic RAG graph, agents, context, memory
|   |   |-- state.py
|   |   |-- runtime.py
|   |   |-- graph.py
|   |   |-- context/
|   |   |-- memory/
|   |   `-- agents/
|   |-- api/                        # FastAPI 和 LLM/API client
|   |   |-- web_app.py
|   |   |-- llm_clients.py
|   |   `-- parallel_processor.py
|   |-- rag/                        # RAG 运行时、检索、rerank、prompt
|   |   |-- research_session.py
|   |   |-- retrieval.py
|   |   |-- retrieval_types.py
|   |   |-- reranking.py
|   |   `-- prompts.py
|   `-- indexing/                   # RAG 准备工作：解析、切分、embedding、建库
|       |-- pipeline.py
|       |-- pdf_parsing.py
|       |-- parsed_reports_merging.py
|       |-- text_splitter.py
|       |-- tables_serialization.py
|       |-- embeddings.py
|       |-- ingestion.py
|       `-- index_metadata.py
|-- scripts/                        # 评测、导入、诊断脚本
|-- tests/                          # 单元测试和端到端记忆测试
|-- web/                            # Vite 前端
`-- data/
```

## 环境准备

推荐使用已有 conda 环境 `rag`：

```powershell
conda activate rag
python -m pip install -r requirements.txt
```

前端依赖：

```powershell
cd web
cmd /c npm install
cd ..
```

## 环境变量

在项目根目录维护 `.env`：

```dotenv
DASHSCOPE_API_KEY=your_dashscope_or_bailian_key
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

RAG_API_PROVIDER=dashscope
ANSWERING_MODEL=glm-5.1
PLANNER_MODEL=glm-5.1
REWRITER_MODEL=qwen-turbo
RAG_MODEL=qwen-turbo
GATE_MODEL=glm-5.1
SYNTHESIS_MODEL=glm-5.1

EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=bge-m3
EMBEDDING_ENDPOINT=http://127.0.0.1:11434/api/embed
```

`AskRequest` 不再携带模型名。Web 请求只传检索参数和会话参数；后端启动前通过 `.env` 决定模型路由。

## 启动服务

```powershell
E:\Anaconda\envs\rag\python.exe -m uvicorn src.api.web_app:app --host 127.0.0.1 --port 8000
```

前端开发：

```powershell
cd web
cmd /c npm run dev
```

## Agentic RAG 流程

核心 graph 位于 `src/agentic_rag/graph.py`：

```text
PlannerAgent
  -> QueryRewriterAgent
  -> RagAgent
  -> SufficientContextAgent
  -> SynthesisAgent
```

证据不足时走补检索循环：

```text
gate insufficient
  -> rewrite_missing
  -> rewrite
  -> retrieve
  -> gate
```

最终回答只依赖本轮 selected evidence ledger。短期记忆可以参与问题补全和检索规划，但不能作为最终回答证据。

## 记忆与上下文

项目采用两层结构：

- SQLite checkpointer：持久化 LangGraph thread-level `AgentState`。
- `ResearchSession`：管理不可序列化或重量级运行时资源，例如 API client、LLM client、retriever、DataFrame、document store、raw evidence cache 和 process-local turns。

可持久化短期记忆位于 `AgentState.research_memory`，包含：

- `focused_companies`
- `years`
- `metrics`
- `last_question_type`
- `last_resolved_question`
- `last_answer_summary`
- `recent_evidence_refs`
- `missing_slots`
- `weak_slots`

`AgentContextManager` 为 Planner、Rewriter、RAG、SCA、Synthesis 分别构造最小必要上下文。Synthesis 不接收旧 summary、Recent conversation、conversation summary、未进入本轮 ledger 的旧 evidence 或 raw retrieval dump。

### Session Memory Window

Phase 5 增加了 session 级记忆窗口，窗口对象是结构化 memory 和证据引用，不是原始 QA 文本。

默认窗口配置位于 `ResearchConfig`：

- `memory_turn_window=5`
- `memory_company_window=3`
- `memory_year_window=4`
- `memory_metric_window=6`
- `memory_evidence_ref_window=12`
- `evidence_memory_turn_window=5`
- `max_evidence_records=40`

`MemoryUpdater` 会把 checkpoint 中的 `ResearchMemory` 裁剪到窗口内；`ResearchSession._prune_evidence_memory()` 会对当前进程内完整 evidence cache 做去重、相关性保留和最近轮次保留。相关性优先级高于纯时间顺序，判断依据包括 company、year、metric 和 slot。

Synthesis 证据边界不变：最终回答仍然只看本轮 selected evidence ledger。

## RAG 准备工作

解析、切分、embedding、建库代码统一放在 `src/indexing/`。

命令行入口：

```powershell
python main.py parse-pdfs
python main.py serialize-tables
python main.py process-reports
```

单独导入 embedding 到 FAISS：

```powershell
E:\Anaconda\envs\rag\python.exe -c "from pathlib import Path; from src.indexing.ingestion import VectorDBIngestor; VectorDBIngestor().process_reports(Path('data/erc2_set/databases/chunked_reports'), Path('data/erc2_set/databases/vector_dbs_bge_m3_ollama'))"
```

## 评测

验证集评测脚本：

```powershell
E:\Anaconda\envs\rag\python.exe scripts\evaluate_rag_validation.py --help
```

主要观察指标：

- Evidence Hit
- Answer Correctness
- Citation Support
- Insufficient Handling
- Follow-up Resolution
- Context Safety

最近保留的有效评测结果位于：

```text
data/eval/rag_validation_rerun_full/
```

## 测试

推荐回归命令：

```powershell
E:\Anaconda\envs\rag\python.exe -m pytest tests\test_agentic_rag.py tests\test_research_session.py tests\test_embeddings.py tests\test_text_splitter.py tests\test_api_requests_dashscope.py tests\test_reranking_dashscope.py -q --basetemp=.\tmp_pytest -p no:cacheprovider
```

快速 import 检查：

```powershell
E:\Anaconda\envs\rag\python.exe -B -c "import src.api.web_app, src.api.llm_clients, src.rag.research_session, src.rag.retrieval, src.indexing.pipeline, src.agentic_rag.graph; print('ok')"
```

