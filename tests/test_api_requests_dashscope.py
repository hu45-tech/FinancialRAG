from pydantic import BaseModel

from src.api.llm_clients import BaseDashScopeProcessor
from src.rag.research_session import ResearchConfig


class SimpleSchema(BaseModel):
    answer: str


class FakeMessage:
    content = '{"answer": "ok"}'


class FakeChoice:
    message = FakeMessage()


class FakeUsage:
    prompt_tokens = 3
    completion_tokens = 2


class FakeCompletion:
    model = "glm-5.1"
    choices = [FakeChoice()]
    usage = FakeUsage()


class FakeDelta:
    def __init__(self, content):
        self.content = content


class FakeStreamChoice:
    def __init__(self, content):
        self.delta = FakeDelta(content)


class FakeStreamChunk:
    def __init__(self, content, model="glm-5.1"):
        self.model = model
        self.choices = [FakeStreamChoice(content)]


class FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **params):
        self.calls.append(params)
        if params.get("stream"):
            return iter([FakeStreamChunk("hello "), FakeStreamChunk("world")])
        return FakeCompletion()


class FakeChat:
    def __init__(self):
        self.completions = FakeCompletions()


class FakeLLM:
    def __init__(self):
        self.chat = FakeChat()


def test_dashscope_processor_parses_structured_response():
    processor = BaseDashScopeProcessor.__new__(BaseDashScopeProcessor)
    processor.llm = FakeLLM()
    processor.default_model = "glm-5.1"

    result = processor.send_message(
        system_content="Return an answer.",
        human_content="hello",
        is_structured=True,
        response_format=SimpleSchema,
    )

    assert result == {"answer": "ok"}
    call = processor.llm.chat.completions.calls[0]
    assert call["model"] == "glm-5.1"
    assert "Return JSON only" in call["messages"][0]["content"]
    assert processor.response_data == {
        "model": "glm-5.1",
        "input_tokens": 3,
        "output_tokens": 2,
    }


def test_dashscope_processor_streams_chat_deltas():
    processor = BaseDashScopeProcessor.__new__(BaseDashScopeProcessor)
    processor.llm = FakeLLM()
    processor.default_model = "glm-5.1"

    chunks = list(
        processor.stream_message(
            system_content="Answer.",
            human_content="hello",
        )
    )

    assert chunks == ["hello ", "world"]
    call = processor.llm.chat.completions.calls[0]
    assert call["stream"] is True
    assert call["model"] == "glm-5.1"
    assert processor.response_data == {
        "model": "glm-5.1",
        "input_tokens": None,
        "output_tokens": None,
    }


def test_research_config_defaults_to_dashscope_glm():
    config = ResearchConfig()

    assert config.api_provider == "dashscope"
    assert config.answering_model == "glm-5.1"
