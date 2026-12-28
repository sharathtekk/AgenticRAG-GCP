from src.config import Settings
from src.services.ollama.client import OllamaClient


def test_langchain_model_uses_client_settings():
    client = OllamaClient(Settings(ollama_host="http://ollama.test:11434"))

    model = client.get_langchain_model(model="test-model", temperature=0.3)

    assert (model.model, model.temperature, model.base_url) == ("test-model", 0.3, "http://ollama.test:11434")
