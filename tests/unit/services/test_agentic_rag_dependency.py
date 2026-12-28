from unittest.mock import MagicMock

from src.config import Settings
from src.dependencies import get_agentic_rag_service


def test_agentic_rag_service_uses_configured_model():
    """Call the real dependency: endpoint tests override it and would miss a signature mismatch."""
    service = get_agentic_rag_service(
        opensearch=MagicMock(),
        ollama=MagicMock(),
        embeddings=MagicMock(),
        langfuse=MagicMock(),
        settings=Settings(ollama_model="test-model"),
    )

    assert service.graph_config.model == "test-model"
