import React, { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

type Company = {
  company_name: string;
  sha1: string;
  currency: string;
  sector: string;
};

type Citation = {
  company_name: string;
  pdf_sha1: string;
  doc_id: string;
  page: number;
  text_preview: string;
};

type TraceStep = {
  step: string;
  query: string;
  company_name?: string | null;
  retrieved_pages: number[];
  notes: string;
};

type AgentStep = {
  event: "status" | "plan" | "rewrite" | "tool" | "gate";
  label: string;
  message: string;
};

type RetrievalResult = {
  company_name?: string;
  query?: string;
  doc_id?: string;
  page: number;
  text?: string;
  text_preview?: string;
  snippet?: string;
  content?: string;
  retrieval_score: number;
  distance?: number;
  relevance_score?: number;
  combined_score?: number;
  retrievers?: string[];
};

type AskResponse = {
  session_id: string;
  answer: string;
  citations: Citation[];
  companies: string[];
  trace: TraceStep[];
  follow_up_context: Record<string, unknown>;
};

type StreamEvent =
  | { event: "status"; message: string }
  | { event: "plan"; message: string; answer_mode?: string; required_slots?: unknown[] }
  | { event: "rewrite"; message: string; loop_count?: number; queries?: unknown[] }
  | { event: "tool"; message: string; loop_count?: number; results?: RetrievalResult[] }
  | { event: "gate"; message: string; is_sufficient?: boolean; missing_slots?: string[]; reason?: string }
  | { event: "delta"; text: string }
  | { event: "done"; payload: AskResponse }
  | { event: "error"; message: string };

type AppConfig = {
  dataset_root: string;
  vector_db_dir: string;
  answering_provider: string;
  answering_model: string;
  reranking_model: string;
  companies: number;
  vector_indexes: number;
};

type Message = {
  id: string;
  role: "user" | "assistant";
  text: string;
  pending?: boolean;
  citations?: Citation[];
  trace?: TraceStep[];
  agentSteps?: AgentStep[];
  agentStepsExpanded?: boolean;
};

const defaultQuestion = "Did ACRES Commercial Realty Corp. mention revenue growth?";

function createId() {
  return crypto.randomUUID();
}

function scoreLabel(result: RetrievalResult) {
  const score = result.combined_score ?? result.relevance_score ?? result.retrieval_score;
  const value = scoreValue(result);
  if (!Number.isFinite(score)) return "Unknown";
  if (value >= 0.74) return "High";
  if (value >= 0.48) return "Medium";
  return "Low";
}

function scoreValue(result: RetrievalResult) {
  const score = result.combined_score ?? result.relevance_score ?? result.retrieval_score ?? result.distance ?? 0;
  if (!Number.isFinite(score)) return 0;
  if (score > 1 && score <= 100) return Math.max(0, Math.min(1, score / 100));
  return Math.max(0, Math.min(1, score));
}

function companyInitials(name: string) {
  const words = name
    .replace(/[,.-]/g, " ")
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2);
  return words.map((word) => word[0]?.toUpperCase()).join("") || "CO";
}

function evidenceText(result: RetrievalResult) {
  return result.text || result.text_preview || result.snippet || result.content || "No excerpt text returned for this evidence item.";
}

function mergeEvidence(current: RetrievalResult[], incoming: RetrievalResult[]) {
  const merged: RetrievalResult[] = [];
  const seen = new Set<string>();
  for (const item of [...incoming, ...current]) {
    const key = `${item.company_name ?? ""}:${item.doc_id ?? ""}:${item.page}`;
    if (seen.has(key)) continue;
    seen.add(key);
    merged.push(item);
  }
  return merged.slice(0, 60);
}

function App() {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [companies, setCompanies] = useState<Company[]>([]);
  const [companyQuery, setCompanyQuery] = useState("");
  const [selectedCompany, setSelectedCompany] = useState("ACRES Commercial Realty Corp.");
  const [question, setQuestion] = useState(defaultQuestion);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const sessionIdRef = useRef<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [evidence, setEvidence] = useState<RetrievalResult[]>([]);
  const [trace, setTrace] = useState<TraceStep[]>([]);
  const [retrievalMode, setRetrievalMode] = useState<"vector" | "hybrid">("vector");
  const [parentPages, setParentPages] = useState(true);
  const [llmReranking, setLlmReranking] = useState(false);
  const [topN, setTopN] = useState(5);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([
      fetch("/api/config").then((response) => response.json()),
      fetch("/api/companies").then((response) => response.json())
    ])
      .then(([configPayload, companiesPayload]) => {
        setConfig(configPayload);
        setCompanies(companiesPayload.companies ?? []);
      })
      .catch((err) => setError(String(err)));
  }, []);

  const filteredCompanies = useMemo(() => {
    const query = companyQuery.trim().toLowerCase();
    const list = query
      ? companies.filter((company) => company.company_name.toLowerCase().includes(query))
      : companies;
    return list.slice(0, 80);
  }, [companies, companyQuery]);

  async function runRetrieve(nextQuestion = question) {
    if (!selectedCompany || !nextQuestion.trim()) return;
    const response = await fetch("/api/retrieve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        company_name: selectedCompany,
        query: nextQuestion,
        retrieval_mode: retrievalMode,
        parent_document_retrieval: parentPages,
        llm_reranking: llmReranking,
        top_n: topN
      })
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "Retrieve failed");
    setEvidence(payload.results ?? []);
  }

  async function ask() {
    const trimmed = question.trim();
    if (!trimmed) return;
    const pendingId = createId();
    setLoading(true);
    setError("");
    setQuestion("");
    setMessages((items) => [
      ...items,
      { id: createId(), role: "user", text: trimmed },
      { id: pendingId, role: "assistant", text: "正在规划研究...", pending: true, agentSteps: [], agentStepsExpanded: false }
    ]);

    try {
      const response = await fetch("/api/ask/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: trimmed,
          session_id: sessionIdRef.current ?? sessionId,
          retrieval_mode: retrievalMode,
          parent_document_retrieval: parentPages,
          llm_reranking: llmReranking,
          top_n_retrieval: topN,
          agentic_mode: true,
          max_agent_loops: 3,
          max_queries_per_loop: 5
        })
      });
      if (!response.ok || !response.body) throw new Error("Ask stream failed");

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let streamedText = "";

      function appendAgentStep(event: AgentStep["event"], label: string, message: string) {
        setMessages((items) =>
          items.map((item) =>
            item.id === pendingId
              ? {
                  ...item,
                  text: streamedText || message,
                  pending: true,
                  agentSteps: [...(item.agentSteps ?? []), { event, label, message }]
                }
              : item
          )
        );
      }

      async function handleEvent(event: StreamEvent) {
        if (event.event === "status") {
          appendAgentStep("status", "Status", event.message);
          return;
        }
        if (event.event === "plan") {
          appendAgentStep("plan", "Planning", event.message);
          return;
        }
        if (event.event === "rewrite") {
          appendAgentStep("rewrite", "Rewriting", event.message);
          return;
        }
        if (event.event === "tool") {
          appendAgentStep("tool", "Retrieving", event.message);
          if (event.results && event.results.length > 0) {
            setEvidence((items) => mergeEvidence(items, event.results ?? []));
          }
          return;
        }
        if (event.event === "gate") {
          appendAgentStep("gate", "Gate", event.message);
          return;
        }
        if (event.event === "delta") {
          streamedText += event.text;
          setMessages((items) =>
            items.map((message) =>
              message.id === pendingId ? { ...message, text: streamedText, pending: false } : message
            )
          );
          return;
        }
        if (event.event === "done") {
          const payload = event.payload;
          sessionIdRef.current = payload.session_id;
          setSessionId(payload.session_id);
          setTrace(payload.trace ?? []);
          setMessages((items) =>
            items.map((message) =>
              message.id === pendingId
                ? {
                    id: pendingId,
                    role: "assistant",
                    text: payload.answer || streamedText,
                    pending: false,
                    citations: payload.citations,
                    trace: payload.trace,
                    agentSteps: message.agentSteps,
                    agentStepsExpanded: message.agentStepsExpanded
                  }
                : message
            )
          );
          return;
        }
        throw new Error(event.message || "Ask stream failed");
      }

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let newlineIndex = buffer.indexOf("\n");
        while (newlineIndex >= 0) {
          const line = buffer.slice(0, newlineIndex).trim();
          buffer = buffer.slice(newlineIndex + 1);
          if (line) await handleEvent(JSON.parse(line) as StreamEvent);
          newlineIndex = buffer.indexOf("\n");
        }
      }
      const tail = buffer.trim();
      if (tail) await handleEvent(JSON.parse(tail) as StreamEvent);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setError(message);
      setMessages((items) =>
        items.map((item) =>
          item.id === pendingId ? { ...item, text: `请求失败：${message}`, pending: false } : item
        )
      );
    } finally {
      setLoading(false);
    }
  }

  function selectCompany(company: Company) {
    setSelectedCompany(company.company_name);
    setQuestion(`Did ${company.company_name} mention revenue growth?`);
  }

  function toggleAgentSteps(messageId: string) {
    setMessages((items) =>
      items.map((item) =>
        item.id === messageId ? { ...item, agentStepsExpanded: !item.agentStepsExpanded } : item
      )
    );
  }

  return (
    <main className="shell">
      <header className="topbar">
        <div>
          <div className="brand">FinancialRAG</div>
          <div className="subtle">Agentic financial research workbench</div>
        </div>
        <div className="statusbar">
          <span>{config?.answering_provider ?? "provider"} / {config?.answering_model ?? "model"}</span>
          <span>{config?.reranking_model ?? "rerank"}</span>
          <span>{config?.companies ?? 0} companies</span>
        </div>
      </header>

      <section className="workspace">
        <aside className="panel companies">
          <div className="panelHeader">
            <h2>Universe</h2>
          </div>
          <input
            className="search"
            value={companyQuery}
            onChange={(event) => setCompanyQuery(event.target.value)}
            placeholder="Find company"
          />
          <div className="companyList">
            {filteredCompanies.map((company) => (
              <button
                key={company.sha1 || company.company_name}
                className={company.company_name === selectedCompany ? "company active" : "company"}
                onClick={() => selectCompany(company)}
              >
                <i>{companyInitials(company.company_name)}</i>
                <span>{company.company_name}</span>
                <small>{company.sector || company.currency || "Report"}</small>
              </button>
            ))}
          </div>
          <div className="controls">
            <label>
              <span>Mode</span>
              <select value={retrievalMode} onChange={(event) => setRetrievalMode(event.target.value as "vector" | "hybrid")}>
                <option value="vector">Vector</option>
                <option value="hybrid">Hybrid</option>
              </select>
            </label>
            <label className="toggle">
              <input type="checkbox" checked={parentPages} onChange={(event) => setParentPages(event.target.checked)} />
              <span>Parent pages</span>
            </label>
            <label className="toggle">
              <input type="checkbox" checked={llmReranking} onChange={(event) => setLlmReranking(event.target.checked)} />
              <span>LLM rerank</span>
            </label>
            <label>
              <span>Top K</span>
              <input type="number" min={1} max={20} value={topN} onChange={(event) => setTopN(Number(event.target.value))} />
            </label>
          </div>
        </aside>

        <section className="panel chat">
          <div className="panelHeader">
            <h2>Research</h2>
            <span>{selectedCompany}</span>
          </div>
          <div className="messages">
            {messages.length === 0 && (
              <div className="empty">
                <strong>{selectedCompany}</strong>
                <p>{defaultQuestion}</p>
              </div>
            )}
            {messages.map((message) => (
              <article key={message.id} className={`message ${message.role}${message.pending ? " pending" : ""}`}>
                <div className="role">{message.role}</div>
                <p>{message.text}</p>
                {message.agentSteps && message.agentSteps.length > 0 && (
                  <div className={`agentSteps${message.agentStepsExpanded ? " expanded" : ""}`}>
                    <button
                      className="agentStepsToggle"
                      type="button"
                      aria-expanded={Boolean(message.agentStepsExpanded)}
                      onClick={() => toggleAgentSteps(message.id)}
                    >
                      <span>Agent steps</span>
                      <strong>{message.agentSteps.length}</strong>
                      <b>{message.agentStepsExpanded ? "Hide" : "Show"}</b>
                    </button>
                    {!message.agentStepsExpanded && (
                      <div className="agentStep latest">
                        <span>{message.agentSteps[message.agentSteps.length - 1].label}</span>
                        <p>{message.agentSteps[message.agentSteps.length - 1].message}</p>
                      </div>
                    )}
                    {message.agentStepsExpanded &&
                      message.agentSteps.map((step, index) => (
                        <div className={`agentStep ${step.event}`} key={`${message.id}-${step.event}-${index}`}>
                          <span>{step.label}</span>
                          <p>{step.message}</p>
                        </div>
                      ))}
                  </div>
                )}
                {message.citations && message.citations.length > 0 && (
                  <div className="citations">
                    {message.citations.map((citation) => (
                      <span key={`${citation.doc_id}-${citation.page}`}>p{citation.page}</span>
                    ))}
                  </div>
                )}
              </article>
            ))}
          </div>
          {error && <div className="error">{error}</div>}
          <div className="composer">
            <textarea
              rows={1}
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder="Ask a financial research question..."
            />
            <button onClick={ask} disabled={loading}>{loading ? "Running" : "Ask"}</button>
          </div>
        </section>

        <aside className="panel evidence">
          <div className="panelHeader">
            <h2>Evidence</h2>
            <button onClick={() => runRetrieve()} disabled={loading}>Refresh</button>
          </div>
          <div className="evidenceList">
            {evidence.length === 0 && (
              <div className="evidenceEmpty">
                Evidence will appear here as the agent retrieves source passages.
              </div>
            )}
            {evidence.map((item, index) => (
              <article className="evidenceItem" key={`${item.company_name}-${item.doc_id}-${item.page}-${index}`}>
                <div className="scoreRail" aria-label={`Relevance ${scoreLabel(item)}`}>
                  <span style={{ "--score-level": scoreValue(item).toFixed(3) } as React.CSSProperties} />
                </div>
                <div className="evidenceHead">
                  <span>{item.company_name || "Source"}</span>
                  <strong>p{item.page}</strong>
                </div>
                <div className="quality">{scoreLabel(item)} relevance</div>
                <div className="evidenceMeta">
                  <span>{item.company_name ? `${item.company_name} · ` : ""}Page {item.page}</span>
                  <span>{scoreLabel(item)}</span>
                </div>
                <p>{evidenceText(item)}</p>
                {item.retrievers && <small>{item.retrievers.join(" + ")}</small>}
              </article>
            ))}
          </div>
        </aside>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
