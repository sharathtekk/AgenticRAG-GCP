from src.services.langfuse.client import LangfuseTracer
from src.services.langfuse.tracer import RAGTracer


def test_rag_tracer_supports_disabled_langfuse_client():
    tracer = object.__new__(LangfuseTracer)
    tracer.client = None
    rag_tracer = RAGTracer(tracer)

    with rag_tracer.trace_request("api_user", "test query") as trace:
        assert trace is None
        with rag_tracer.trace_embedding(trace, "test query") as span:
            assert span is None
        with rag_tracer.trace_search(trace, "test query", 3) as span:
            assert span is None
            rag_tracer.end_search(span, [], [], 0)
        with rag_tracer.trace_prompt_construction(trace, []) as span:
            assert span is None
            rag_tracer.end_prompt(span, "")
        with rag_tracer.trace_generation(trace, "model", "") as span:
            assert span is None
            rag_tracer.end_generation(span, "", "model")
        rag_tracer.end_request(trace, "", 0)
