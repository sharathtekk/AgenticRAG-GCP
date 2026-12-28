import httpx
import pytest
from src.config import ArxivSettings
from src.exceptions import PDFDownloadException
from src.services.arxiv import client as arxiv_module
from src.services.arxiv.client import ArxivClient

URL = "https://arxiv.org/pdf/2024.0001v1"


class BrokenStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"%PDF-partial"
        raise httpx.ReadError("connection dropped")


@pytest.fixture
def arxiv_client(tmp_path):
    return ArxivClient(
        ArxivSettings(rate_limit_delay=0, download_retry_delay_base=0, download_max_retries=2, pdf_cache_dir=str(tmp_path))
    )


def serve(monkeypatch, make_response):
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: make_response())
    monkeypatch.setattr(arxiv_module.httpx, "AsyncClient", lambda **kwargs: real_client(transport=transport, **kwargs))


async def test_interrupted_download_leaves_nothing_in_cache(arxiv_client, monkeypatch, tmp_path):
    serve(monkeypatch, lambda: httpx.Response(200, stream=BrokenStream()))

    with pytest.raises(PDFDownloadException):
        await arxiv_client._download_with_retry(URL, tmp_path / "paper.pdf")

    assert list(tmp_path.iterdir()) == []


async def test_successful_download_is_moved_into_place(arxiv_client, monkeypatch, tmp_path):
    serve(monkeypatch, lambda: httpx.Response(200, content=b"%PDF-complete"))

    assert await arxiv_client._download_with_retry(URL, tmp_path / "paper.pdf")

    assert [p.name for p in tmp_path.iterdir()] == ["paper.pdf"]
    assert (tmp_path / "paper.pdf").read_bytes() == b"%PDF-complete"
