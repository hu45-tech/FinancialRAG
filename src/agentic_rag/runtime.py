from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, Literal

from src.agentic_rag.context import AgentContextManager
from src.agentic_rag.memory import MemoryUpdater
from src.agentic_rag.state import AgentEventName, agent_event


AgentRole = Literal["planner", "rewriter", "rag", "gate", "synthesis"]


class AgentRuntime:
    """Shared runtime services for Agentic RAG agents."""

    def __init__(self, session: Any):
        self.session = session
        self.contexts = AgentContextManager(session)
        self.memory_updater = MemoryUpdater(session)

    def model_for(self, role: AgentRole) -> str:
        config = self.session.config
        configured = getattr(config, f"{role}_model", "")
        return configured or config.answering_model

    def event(self, event: AgentEventName, **payload: Any) -> dict[str, Any]:
        return agent_event(event, **payload)

    def to_jsonable(self, value: Any) -> Any:
        if is_dataclass(value):
            return {key: self.to_jsonable(item) for key, item in asdict(value).items()}
        if isinstance(value, list):
            return [self.to_jsonable(item) for item in value]
        if isinstance(value, dict):
            return {key: self.to_jsonable(item) for key, item in value.items()}
        return value
