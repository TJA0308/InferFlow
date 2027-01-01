import asyncio
import io
import threading
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import model
from app.main import MAX_BYTES, app

PHOTO = Path(__file__).parent / "fixtures" / "cardboard.jpg"  # from TrashNet's test split


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # "with" runs startup, which loads the real model
        yield c


def post(client, content, name="photo.jpg"):
    return client.post("/predict", files={"file": (name, content)})


def test_good_image(client):
    response = post(client, PHOTO.read_bytes())
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "cardboard"
    assert 0 < body["confidence"] <= 1


def test_transparent_png_is_accepted(client):
    buffer = io.BytesIO()
    Image.new("RGBA", (300, 300), (200, 150, 90, 128)).save(buffer, "PNG")
    assert post(client, buffer.getvalue()).status_code == 200


@pytest.mark.parametrize(
    "content",
    [b"this is text, not a photo", b"", PHOTO.read_bytes()[:2000]],
    ids=["text", "empty", "cut off"],
)
def test_unreadable_file(client, content):
    # Named .jpg on purpose: the content decides, not the name.
    response = post(client, content)
    assert response.status_code == 400
    assert "not a readable" in response.json()["detail"]


def test_missing_file(client):
    assert client.post("/predict").status_code == 422


def test_oversized_file(client):
    response = post(client, b"\0" * (MAX_BYTES + 20_000))
    assert response.status_code == 413


def test_oversized_file_without_a_declared_size(client):
    def chunks():
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.jpg"\r\n\r\n'
        yield b"\0" * (MAX_BYTES + 1)
        yield b"\r\n--b--\r\n"

    headers = {"content-type": "multipart/form-data; boundary=b"}
    response = client.post("/predict", content=chunks(), headers=headers)
    assert response.status_code == 413


def test_too_many_pixels(client, monkeypatch):
    monkeypatch.setattr(model, "MAX_PIXELS", 100)
    response = post(client, PHOTO.read_bytes())
    assert response.status_code == 400
    assert "too many pixels" in response.json()["detail"]


def test_other_requests_are_answered_while_the_model_runs():
    started, release = threading.Event(), threading.Event()

    class SlowClassifier:
        def preprocess(self, photo):
            return photo

        def predict_batch(self, inputs):
            started.set()
            assert release.wait(10), "the event loop was blocked"
            return [("glass", 0.9)]

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            slow = asyncio.create_task(c.post("/predict", files={"file": ("a", b"x")}))
            while not started.is_set():
                await asyncio.sleep(0.001)
            health = await c.get("/health")
            assert not slow.done()
            release.set()
            return health, await slow

    original = getattr(app.state, "classifier", None)
    app.state.classifier = SlowClassifier()
    try:
        health, slow = asyncio.run(scenario())
    finally:
        app.state.classifier = original
    assert health.status_code == 200
    assert slow.json() == {"label": "glass", "confidence": 0.9}
