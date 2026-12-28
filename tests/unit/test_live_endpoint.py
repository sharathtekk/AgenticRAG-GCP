from fastapi import FastAPI
from fastapi.testclient import TestClient
from src.routers import ping


def test_live_needs_no_backing_services():
    """The app here has no state at all, so any dependency lookup would fail."""
    app = FastAPI()
    app.include_router(ping.router, prefix="/api/v1")

    response = TestClient(app).get("/api/v1/live")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}
