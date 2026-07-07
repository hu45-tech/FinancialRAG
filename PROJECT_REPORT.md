# FinancialRAG 项目介绍报告

## 1. 项目定位

FinancialRAG 是一个面向公司年报、财务报告 PDF 和结构化报告数据的本地金融研究系统。它不是简单的“向量检索 + 大模型回答”演示，而是一个模拟金融分析师工作方式的 Agentic RAG 工作台。

系统的目标是：用户提出财务研究问题后，系统先理解问题、拆解证据需求、规划检索路径，再从本地财报语料中检索证据，审查证据是否足够；证据缺失时继续补检索，最后生成带页码引用和证据边界的回答。

当前系统具备以下能力：

- 本地年报知识库检索
- bge-m3 embedding 向量库
- BM25 关键词检索增强
- Planner、Rewriter、RAG、SCA、Synthesis 五 Agent 流程
- LangGraph StateGraph 编排
- SQLite checkpointer 持久化短期记忆
- AgentContextManager 为不同 Agent 构造最小必要上下文
- MemoryUpdater 在每轮结束后写回结构化短期记忆
- Evidence reducer 控制证据质量和上下文规模
- DashScope OpenAI-compatible LLM 调用
- FastAPI 后端和 React/Vite Web 工作台
- 流式回答和 Agent 过程可视化

## 2. 总体架构

```text
Web Workbench
  -> FastAPI Backend
  -> ResearchSession
  -> AgenticResearchGraph
  -> Local Report Stores
```

### Web Workbench

前端是一个金融研究工作台。左栏管理公司 universe 和检索配置，中间是研究对话，右栏展示 evidence。Web 请求不携带模型名，模型选择统一由后端 `.env` 控制。

### FastAPI Backend

后端入口位于 `src/api/web_app.py`，主要提供：

- `/api/config`
- `/api/companies`
- `/api/retrieve`
- `/api/ask`
- `/api/ask/stream`

流式问答接口以 NDJSON 返回事件：

```text
plan
rewrite
tool
gate
status
delta
done
error
```

### ResearchSession

`ResearchSession` 位于 `src/rag/research_session.py`，负责管理运行时资源：

- API / LLM clients
- vector retriever 和 hybrid retriever
- companies DataFrame
- document store
- raw evidence cache
- process-local turns

这些资源不可序列化或较重，不进入 checkpointer。可持久化短期状态放在 `AgentState.research_memory`。

### AgenticResearchGraph

核心 graph 位于 `src/agentic_rag/graph.py`：

```text
PlannerAgent
  -> QueryRewriterAgent
  -> RagAgent
  -> SufficientContextAgent
  -> SynthesisAgent
```

证据不足时，Graph 会走条件边回到 Rewriter：

```text
gate insufficient
  -> rewrite_missing
  -> rewrite
  -> retrieve
  -> gate
```

同一个 `thread_id` 下，新建 `ResearchSession` 也可以从 checkpoint 恢复 `ResearchMemory`；不同 `thread_id` 的 memory 互相隔离。

## 3. 记忆系统

项目采用双层结构：

- SQLite checkpointer：持久化 LangGraph thread-level `AgentState`。
- ResearchSession：管理不可序列化和重量级运行时资源。

`ResearchMemory` 是可序列化短期记忆，字段包括：

- `focused_companies`
- `years`
- `metrics`
- `last_question_type`
- `last_resolved_question`
- `last_answer_summary`
- `recent_evidence_refs`
- `missing_slots`
- `weak_slots`

记忆只服务连续追问解析和补检索规划，不作为最终回答证据来源。最终回答仍然严格依赖本轮 selected evidence ledger。

## 4. Context Manager

`AgentContextManager` 位于 `src/agentic_rag/context/manager.py`。它为不同 Agent 构造最小必要上下文：

- Planner：latest user question、ResearchMemory、known companies、recent turn summaries
- Rewriter：resolved question、required slots、focused companies / years / metrics、missing slots、recent evidence refs
- RAG：search queries、retrieval mode、loop count、missing slots、corpus hints
- SCA：required slots、current-round compact evidence ledger、loop count
- Synthesis：current-round selected evidence ledger、citations、sufficiency audit note、missing / weak slots

Synthesis 不接收：

- Recent conversation
- conversation summary
- last_answer_summary
- 未进入本轮 ledger 的旧 evidence
- raw retrieval dump

## 5. 连续追问

轻量连续追问解析用于处理常见省略问题，例如：

```text
Q1: Compare ACRES 2022 and 2021 revenues.
Q2: What about operating income?
```

系统会基于上一轮 `ResearchMemory` 将 Q2 补全为自包含问题，再交给 QueryRewriter 生成检索 query。补全后的问题应包含公司、年份和新指标，例如 ACRES、2022、2021、operating income。

## 6. MemoryUpdater

`MemoryUpdater` 位于 `src/agentic_rag/memory/updater.py`，每轮结束后将结构化状态写回 `AgentState.research_memory`：

- 成功回答：更新公司、年份、指标、resolved question、question type、answer preview、recent evidence refs、missing / weak slots。
- clarify turn：可以更新 question type 和 missing / weak slots，但不能用空 slots 覆盖已有有效上下文。
- 空证据或失败轮次：只能补充缺什么，不能把已有有效 memory 刷成空白。

`recent_evidence_refs` 只保存轻量引用：

- `evidence_id`
- `slot_id`
- `company_name`
- `doc_id`
- `page`
- `query`
- `years`
- `metrics`
- `source`
- `score`

不保存完整 evidence text 或 raw retrieval dump。

## 7. Session Memory Window

Phase 5 将 session 记忆窗口制度化。窗口对象不是原始多轮 QA 文本，而是结构化 memory、轻量 evidence refs 和当前进程内的完整 evidence cache。

默认配置：

- `memory_turn_window=5`
- `memory_company_window=3`
- `memory_year_window=4`
- `memory_metric_window=6`
- `memory_evidence_ref_window=12`
- `evidence_memory_turn_window=5`
- `max_evidence_records=40`

`MemoryUpdater` 负责裁剪可持久化 `ResearchMemory`：

- 公司最多保留最近 3 个。
- 年份最多保留最近 4 个。
- 指标最多保留最近 6 个。
- `recent_evidence_refs` 合并本轮 refs 和相关旧 refs，最多 12 条。
- clarify / 空证据失败轮次仍不能把有效 memory 刷成空白。

`ResearchSession._prune_evidence_memory()` 负责裁剪当前进程内完整 evidence cache：

- 先按 `(company_name, doc_id, page, query)` 去重。
- 优先保留与当前 company / year / metric / slot 相关的旧证据。
- 再补充最近 turn 的证据。
- 最终不超过 `max_evidence_records`。

这一步仍然不引入 TTL、长期记忆或旧 evidence 自动进入 Synthesis。最终回答仍只依赖本轮 selected evidence ledger。

## 8. 代码分层

当前核心目录如下：

```text
src/
  api/
    web_app.py
    llm_clients.py
    parallel_processor.py

  rag/
    research_session.py
    retrieval.py
    retrieval_types.py
    reranking.py
    prompts.py

  indexing/
    pipeline.py
    pdf_parsing.py
    parsed_reports_merging.py
    text_splitter.py
    tables_serialization.py
    embeddings.py
    ingestion.py
    index_metadata.py

  agentic_rag/
    state.py
    runtime.py
    graph.py
    context/
      manager.py
    memory/
      updater.py
    agents/
      planner_agent.py
      query_rewriter_agent.py
      rag_agent.py
      sufficient_context_agent.py
      synthesis_agent.py
```

分层原则：

- `api/`：对外 HTTP 接口和外部 LLM/API 调用封装。
- `rag/`：在线问答运行时、检索、rerank、prompt 和会话编排。
- `indexing/`：离线 RAG 准备工作，包括 PDF 解析、表格序列化、切分、embedding 和建库。
- `agentic_rag/`：Agentic graph、Agent、上下文工程和短期记忆。

## 9. 评测

当前验证重点：

- Evidence Hit
- Answer Correctness
- Citation Support
- Insufficient Handling
- Follow-up Resolution
- Context Safety

保留的有效结果目录：

```text
data/eval/rag_validation_rerun_full/
```

评测脚本位于：

```text
scripts/evaluate_rag_validation.py
```

## 10. 验证命令

回归测试：

```powershell
E:\Anaconda\envs\rag\python.exe -m pytest tests\test_agentic_rag.py tests\test_research_session.py tests\test_embeddings.py tests\test_text_splitter.py tests\test_api_requests_dashscope.py tests\test_reranking_dashscope.py -q --basetemp=.\tmp_pytest -p no:cacheprovider
```

快速导入检查：

```powershell
E:\Anaconda\envs\rag\python.exe -B -c "import src.api.web_app, src.api.llm_clients, src.rag.research_session, src.rag.retrieval, src.indexing.pipeline, src.agentic_rag.graph; print('ok')"
```

