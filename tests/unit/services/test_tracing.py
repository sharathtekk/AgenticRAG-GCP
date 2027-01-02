# Story 6.1: added. The earlier tracer test passed although nothing was being traced.
"""Tracing tests against the real Langfuse library.

Spans are recorded in memory. The configured host is a local socket that accepts
connections and never answers, which is how an unreachable Langfuse behaves.
No other services are needed.
"""

import socket
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from src import dependencies
from src.config import LangfuseSettings
from src.routers import agentic_ask
from src.routers.ask import ask_router, stream_router
from src.schemas.api.ask import AskResponse
from src.services.agents.factory import make_agentic_rag_service
from src.services.agents.models import GradeDocuments, GuardrailScoring
from src.services.langfuse import client as langfuse_client

ROOT = Path(__file__).parents[3]
RAG_STEPS = {"rag_request", "query_embedding", "search_retrieval", "prompt_construction", "llm_generation"}
AGENT_STEPS = {
    "agentic_rag_request",
    "guardrail_validation",
    "document_retrieval_initiation",
    "document_grading",
    "answer_generation",
    "FakeModel",
}
QUESTION = {"query": "What is attention?"}


class FakeModel(FakeListChatModel):
    def with_structured_output(self, schema, **_):
        replies = {
            GuardrailScoring: GuardrailScoring(score=90, reason="research question"),
            GradeDocuments: GradeDocuments(binary_score="yes", reasoning="relevant"),
        }
        return Mock(ainvoke=AsyncMock(return_value=replies[schema]))


@pytest.fixture(scope="module")
def silent_host():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(100)
    yield f"http://127.0.0.1:{server.getsockname()[1]}"
    server.close()


def make_tracer(monkeypatch, host, enabled=True):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    real = langfuse_client.Langfuse
    monkeypatch.setattr(langfuse_client, "Langfuse", lambda **kw: real(**kw, tracer_provider=provider, timeout=1))
    settings = LangfuseSettings(
        _env_file=None,
        enabled=enabled,
        # The library keeps one client per public key, so each test needs its own
        public_key=f"pk-lf-{uuid.uuid4()}",
        secret_key="sk-lf-test",
        host=host,
        debug=False,
    )
    return langfuse_client.LangfuseTracer(SimpleNamespace(langfuse=settings)), exporter


def make_api(tracer):
    hit = {"chunk_text": "Transformers use self-attention. " * 5, "arxiv_id": "1706.03762", "title": "Attention", "score": 0.9}
    search = Mock(search_unified=Mock(return_value={"hits": [hit], "total": 1}))
    embeddings = Mock(embed_query=AsyncMock(return_value=[0.0] * 1024))

    async def stream(**_):
        yield {"response": "Self-attention."}
        yield {"done": True}

    ollama = Mock(
        get_langchain_model=Mock(return_value=FakeModel(responses=["Self-attention."])),
        generate_rag_answer=AsyncMock(return_value={"answer": "Self-attention."}),
        generate_rag_answer_stream=stream,
    )
    agent = make_agentic_rag_service(
        opensearch_client=search, ollama_client=ollama, embeddings_client=embeddings, langfuse_tracer=tracer
    )

    app = FastAPI()
    app.include_router(ask_router, prefix="/api/v1")
    app.include_router(stream_router, prefix="/api/v1")
    app.include_router(agentic_ask.router)
    app.dependency_overrides = {
        dependencies.get_opensearch_client: lambda: search,
        dependencies.get_embeddings_service: lambda: embeddings,
        dependencies.get_ollama_client: lambda: ollama,
        dependencies.get_langfuse_tracer: lambda: tracer,
        dependencies.get_cache_client: lambda: None,
        dependencies.get_agentic_rag_service: lambda: agent,
    }
    return TestClient(app)


def spans_by_name(exporter):
    return {span.name: span for span in exporter.get_finished_spans()}


def assert_one_trace(exporter, expected):
    spans = spans_by_name(exporter)
    assert expected <= set(spans), f"missing: {expected - set(spans)}"
    assert len({span.context.trace_id for span in spans.values()}) == 1


@pytest.mark.parametrize("endpoint", ["ask", "stream"])
def test_rag_question_is_one_trace_with_each_step(monkeypatch, silent_host, endpoint):
    tracer, exporter = make_tracer(monkeypatch, silent_host)
    response = make_api(tracer).post(f"/api/v1/{endpoint}", json=QUESTION)

    assert "Self-attention." in response.text
    assert_one_trace(exporter, RAG_STEPS)
    generation = spans_by_name(exporter)["llm_generation"]
    assert generation.attributes["langfuse.observation.type"] == "generation"
    assert "Self-attention." in generation.attributes["langfuse.observation.output"]


@pytest.mark.parametrize("endpoint", ["ask", "stream"])
def test_cached_answer_is_traced_without_errors(monkeypatch, silent_host, caplog, endpoint):
    tracer, exporter = make_tracer(monkeypatch, silent_host)
    api = make_api(tracer)
    cached = AskResponse(query="q", answer="Cached.", sources=[], chunks_used=1, search_mode="hybrid")
    api.app.dependency_overrides[dependencies.get_cache_client] = lambda: Mock(
        find_cached_response=AsyncMock(return_value=cached)
    )

    response = api.post(f"/api/v1/{endpoint}", json=QUESTION)

    assert "Cached." in response.text
    assert "Cached." in spans_by_name(exporter)["rag_request"].attributes["langfuse.observation.output"]
    assert not [r for r in caplog.records if r.name.startswith("src.") and r.levelname == "ERROR"]


def test_agent_question_is_one_trace_with_each_step_and_model_call(monkeypatch, silent_host):
    tracer, exporter = make_tracer(monkeypatch, silent_host)
    response = make_api(tracer).post("/api/v1/ask-agentic", json=QUESTION)

    assert response.status_code == 200, response.text
    assert_one_trace(exporter, AGENT_STEPS)
    root = spans_by_name(exporter)["agentic_rag_request"]
    assert response.json()["trace_id"] == format(root.context.trace_id, "032x")


def test_feedback_adds_a_score_to_the_trace(monkeypatch, silent_host):
    tracer, _ = make_tracer(monkeypatch, silent_host)
    create_score = Mock(spec=tracer.client.create_score)
    monkeypatch.setattr(tracer.client, "create_score", create_score)

    response = make_api(tracer).post("/api/v1/feedback", json={"trace_id": "a" * 32, "score": 1, "comment": "good"})

    assert response.status_code == 200, response.text
    create_score.assert_called_once_with(trace_id="a" * 32, name="user-feedback", value=1, comment="good")


@pytest.mark.parametrize("endpoint", ["ask", "stream", "ask-agentic"])
def test_unreachable_langfuse_does_not_slow_answers(monkeypatch, silent_host, endpoint):
    def timed(enabled):
        api = make_api(make_tracer(monkeypatch, silent_host, enabled=enabled)[0])
        start = time.perf_counter()
        response = api.post(f"/api/v1/{endpoint}", json=QUESTION)
        assert "Self-attention." in response.text
        return time.perf_counter() - start

    assert timed(True) - timed(False) < 2


@pytest.mark.parametrize("endpoint", ["ask", "stream", "ask-agentic"])
def test_tracing_off_answers_without_errors(monkeypatch, silent_host, caplog, endpoint):
    tracer, exporter = make_tracer(monkeypatch, silent_host, enabled=False)
    response = make_api(tracer).post(f"/api/v1/{endpoint}", json=QUESTION)

    assert "Self-attention." in response.text
    assert not exporter.get_finished_spans()
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


def test_settings_read_the_double_underscore_names(monkeypatch):
    monkeypatch.setenv("LANGFUSE__PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE__SECRET_KEY", "sk-lf-test")

    settings = LangfuseSettings(_env_file=None)

    assert (settings.public_key, settings.secret_key) == ("pk-lf-test", "sk-lf-test")


def test_compose_uses_the_names_the_app_reads():
    compose = (ROOT / "compose.yml").read_text(encoding="utf-8")

    assert "LANGFUSE__HOST=" in compose
    assert "- LANGFUSE_HOST=" not in compose and "- LANGFUSE_DEBUG=" not in compose
