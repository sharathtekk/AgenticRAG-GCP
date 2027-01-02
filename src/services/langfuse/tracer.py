"""Simple, efficient Langfuse tracing utility for RAG pipeline."""

import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from .client import LangfuseTracer


class RAGTracer:
    """Clean, purpose-built tracer for RAG operations."""

    def __init__(self, tracer: LangfuseTracer):
        self.tracer = tracer

    @contextmanager
    def trace_request(self, user_id: str, query: str):
        """Main request trace context manager."""
        metadata = {"user_id": user_id, "session_id": f"session_{user_id}", "simplified_tracing": True}
        with self.tracer.start_span(name="rag_request", input_data={"query": query}, metadata=metadata) as trace:
            # Story 6.1: name the trace and record who asked. The flush() that made each request wait is removed.
            self.tracer.update_trace(
                trace, name="rag_request", user_id=user_id, session_id=f"session_{user_id}", input={"query": query}
            )
            yield trace

    @contextmanager
    def trace_embedding(self, trace, query: str):
        """Query embedding operation with timing."""
        start_time = time.time()
        with self.tracer.start_span(
            # Story 6.1: each step passes parent=trace, so a request appears as one trace.
            name="query_embedding", input_data={"query": query, "query_length": len(query)}, parent=trace
        ) as span:
            try:
                yield span
            finally:
                duration = time.time() - start_time
                # Story 6.1: record only the duration, so a failed embedding is no longer overwritten as successful.
                self.tracer.update_span(span, metadata={"embedding_duration_ms": round(duration * 1000, 2)})

    @contextmanager
    def trace_search(self, trace, query: str, top_k: int):
        """Search operation with timing."""
        with self.tracer.start_span(name="search_retrieval", input_data={"query": query, "top_k": top_k}, parent=trace) as span:
            yield span

    def end_search(self, span, chunks: List[Dict], arxiv_ids: List[str], total_hits: int):
        """End search span with essential results."""
        if not span:
            return

        self.tracer.update_span(
            span=span,
            output={
                "chunks_returned": len(chunks),
                "unique_papers": len(set(arxiv_ids)),
                "total_hits": total_hits,
                "arxiv_ids": list(set(arxiv_ids)),
            },
        )

    @contextmanager
    def trace_prompt_construction(self, trace, chunks: List[Dict]):
        """Prompt building with timing."""
        with self.tracer.start_span(name="prompt_construction", input_data={"chunk_count": len(chunks)}, parent=trace) as span:
            yield span

    def end_prompt(self, span, prompt: str):
        """End prompt span with final prompt."""
        if not span:
            return

        self.tracer.update_span(
            span=span,
            output={
                "prompt_length": len(prompt),
                # Don't duplicate the full prompt here since it's in llm_generation input
                "prompt_preview": prompt[:200] + "..." if len(prompt) > 200 else prompt,
            },
        )

    @contextmanager
    def trace_generation(self, trace, model: str, prompt: str):
        """LLM generation with timing."""
        with self.tracer.start_span(
            # Story 6.1: recorded as a generation with its model, so Langfuse shows it as a model call.
            name="llm_generation",
            input_data=prompt,
            metadata={"prompt_length": len(prompt)},
            parent=trace,
            as_type="generation",
            model=model,
        ) as span:
            yield span

    def end_generation(self, span, response: str, model: str):
        """End generation span with response."""
        if not span:
            return

        self.tracer.update_span(span=span, output=response, metadata={"response_length": len(response), "model_used": model})

    def end_request(self, trace, response: str, total_duration: float):
        """End main request trace."""
        if not trace:
            return

        output = {"answer": response, "total_duration_seconds": round(total_duration, 3), "response_length": len(response)}
        self.tracer.update_span(trace, output=output)
        # Story 6.1: also show the answer on the trace itself.
        self.tracer.update_trace(trace, output=output)
