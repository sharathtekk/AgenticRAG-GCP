import logging
from contextlib import contextmanager
from typing import Any, Dict, Optional

from langfuse import Langfuse
from src.config import Settings

logger = logging.getLogger(__name__)


# Story 6.1: rewritten to use methods that exist in the installed Langfuse library (3.9.0).
class LangfuseTracer:
    """Wrapper for the Langfuse v3 client.

    Tracing is optional: no method here raises into the request that is being traced.
    Traces are sent in the background, so requests never wait for Langfuse.
    """

    def __init__(self, settings: Settings):
        self.settings = settings.langfuse
        self.client: Optional[Langfuse] = None

        if self.settings.enabled and self.settings.public_key and self.settings.secret_key:
            try:
                self.client = Langfuse(
                    public_key=self.settings.public_key,
                    secret_key=self.settings.secret_key,
                    host=self.settings.host,
                    flush_at=self.settings.flush_at,
                    flush_interval=self.settings.flush_interval,
                    debug=self.settings.debug,
                )
                logger.info(f"Langfuse v3 tracing initialized (host: {self.settings.host})")
            except Exception as e:
                logger.error(f"Failed to initialize Langfuse: {e}")
                self.client = None
        else:
            logger.info("Langfuse tracing disabled or missing credentials")

    # Story 6.1: added. The agent's steps called this and end_span(), which did not exist, so their details were lost.
    def create_span(
        self,
        trace: Any = None,
        name: str = "span",
        input_data: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
        as_type: str = "span",
        model: Optional[str] = None,
    ):
        """
        Create a span under `trace`, or a new trace when no parent is given.

        The caller ends it with end_span().

        Returns:
            The span, or None if tracing is disabled or failed
        """
        if not self.client:
            return None

        try:
            kwargs: Dict[str, Any] = {"name": name, "input": input_data, "metadata": metadata}
            if as_type == "generation":
                parent = trace or self.client
                return parent.start_observation(as_type="generation", model=model, **kwargs)
            return (trace or self.client).start_span(**kwargs)
        except Exception as e:
            logger.error(f"Error creating span: {e}")
            return None

    def update_span(
        self,
        span,
        output: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
        level: Optional[str] = None,
        status_message: Optional[str] = None,
    ):
        """Add output, metadata or an error level to a span. Does not end it."""
        if not span:
            return

        values = {"output": output, "metadata": metadata, "level": level, "status_message": status_message}
        try:
            span.update(**{key: value for key, value in values.items() if value is not None})
        except Exception as e:
            logger.error(f"Error updating span: {e}")

    def end_span(
        self,
        span,
        output: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
        level: Optional[str] = None,
        status_message: Optional[str] = None,
    ):
        """Update a span and end it."""
        if not span:
            return

        self.update_span(span, output=output, metadata=metadata, level=level, status_message=status_message)
        try:
            span.end()
        except Exception as e:
            logger.error(f"Error ending span: {e}")

    @contextmanager
    # Story 6.1: client.span() does not exist in this library, so /ask and /stream recorded nothing.
    # Spans are passed their parent instead of being made "current", which is safe across streaming yields.
    def start_span(
        self,
        name: str,
        input_data: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
        parent: Any = None,
        as_type: str = "span",
        model: Optional[str] = None,
    ):
        """
        Span that ends when the block ends.

        The span is not made "current", so it is safe to use around the yields of a
        streaming response. Pass `parent` to nest it.
        """
        span = self.create_span(parent, name, input_data, metadata, as_type=as_type, model=model)
        try:
            yield span
        finally:
            self.end_span(span)

    # Story 6.1: added to set the trace's user, session, input and output.
    def update_trace(self, span, **values):
        """Set trace-wide values (name, user_id, session_id, input, output, metadata)."""
        if not span:
            return

        try:
            span.update_trace(**values)
        except Exception as e:
            logger.error(f"Error updating trace: {e}")

    @contextmanager
    # Story 6.1: now opens a real root span, so agent steps and model calls join one trace.
    def trace_langgraph_agent(self, name: str, input_data: Any = None, metadata: Optional[Dict[str, Any]] = None):
        """
        Root span for one agent run. It is the current span inside the block, so the
        callback handler's model calls and graph steps join the same trace.

        Yields:
            The root span, or None if tracing is disabled or failed
        """
        manager = None
        span = None
        if self.client:
            try:
                manager = self.client.start_as_current_span(name=name, input=input_data, metadata=metadata)
                span = manager.__enter__()
            except Exception as e:
                logger.error(f"Error creating trace: {e}")
                manager = None

        try:
            yield span
        finally:
            if manager:
                try:
                    manager.__exit__(None, None, None)
                except Exception as e:
                    logger.error(f"Error ending trace: {e}")

    def get_callback_handler(self):
        """CallbackHandler for LangChain/LangGraph, or None if tracing is disabled."""
        if not self.client:
            return None

        try:
            from langfuse.langchain import CallbackHandler

            # Story 6.1: the old arguments are not accepted by this library version.
            return CallbackHandler(public_key=self.settings.public_key)
        except Exception as e:
            logger.error(f"Error creating CallbackHandler: {e}")
            return None

    # Story 6.1: read the ID from the span, so it can be returned for feedback.
    def get_trace_id(self, trace=None) -> Optional[str]:
        """Trace ID of the given span, used to attach feedback later."""
        return getattr(trace, "trace_id", None) if self.client else None

    def submit_feedback(
        self,
        trace_id: str,
        score: float,
        name: str = "user-feedback",
        comment: Optional[str] = None,
    ) -> bool:
        """
        Add a user feedback score to a trace.

        Args:
            trace_id: Trace ID returned with the answer
            score: Feedback score (0-1 or -1 to 1)
            name: Name of the score (default: "user-feedback")
            comment: Optional feedback comment

        Returns:
            True if the score was queued for sending, False otherwise
        """
        if not self.client:
            logger.warning("Cannot submit feedback: Langfuse is disabled")
            return False

        try:
            # Story 6.1: client.score() does not exist, so feedback failed. create_score() queues it in the background.
            self.client.create_score(trace_id=trace_id, name=name, value=score, comment=comment)
            logger.info(f"Submitted feedback for trace {trace_id}: score={score}")
            return True
        except Exception as e:
            logger.error(f"Error submitting feedback: {e}")
            return False

    def flush(self):
        """Send pending traces now. Blocks, so do not call it while a request waits."""
        if self.client:
            try:
                self.client.flush()
            except Exception as e:
                logger.error(f"Error flushing Langfuse: {e}")

    def shutdown(self):
        """Send pending traces and stop the client."""
        if self.client:
            try:
                self.client.shutdown()
            except Exception as e:
                logger.error(f"Error shutting down Langfuse: {e}")
