import asyncio
import contextlib
import io
import threading
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main, model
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


class SlowClassifier:
    """Holds every model call until released, and counts how many overlap."""

    def __init__(self):
        self.started, self.release = threading.Event(), threading.Event()
        self.lock = threading.Lock()
        self.running = self.most_at_once = 0

    def preprocess(self, photo):
        return photo

    def predict_batch(self, inputs):
        with self.lock:
            self.running += 1
            self.most_at_once = max(self.most_at_once, self.running)
        self.started.set()
        assert self.release.wait(10), "the event loop was blocked"
        with self.lock:
            self.running -= 1
        return [("glass", 0.9)]


def run_slow(monkeypatch, turn, n_requests):
    """Send requests at once; check /health answers while they are held."""
    slow = SlowClassifier()
    monkeypatch.setattr(app.state, "classifier", slow, raising=False)
    monkeypatch.setattr(app.state, "turn", turn, raising=False)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            tasks = [
                asyncio.create_task(c.post("/predict", files={"file": ("a", b"x")}))
                for _ in range(n_requests)
            ]
            while not slow.started.is_set():
                await asyncio.sleep(0.001)
            await asyncio.sleep(0.1)  # let any overlapping calls start too
            health = await c.get("/health")
            assert not any(t.done() for t in tasks)
            slow.release.set()
            return health, await asyncio.gather(*tasks)

    health, responses = asyncio.run(scenario())
    assert health.status_code == 200
    assert all(r.json() == {"label": "glass", "confidence": 0.9} for r in responses)
    return slow.most_at_once


def test_other_requests_are_answered_while_the_model_runs(monkeypatch):
    assert run_slow(monkeypatch, contextlib.nullcontext(), 3) == 3


def test_serial_mode_runs_one_model_call_at_a_time(monkeypatch):
    assert run_slow(monkeypatch, asyncio.Lock(), 3) == 1


class StubBusy(Exception):
    pass


class StubBatcher:
    """Stands in for app/batcher.py, to test only how the API uses it."""

    def __init__(self, predict_batch, **settings):
        self.settings, self.calls, self.full = settings, [], False

    async def start(self):
        self.calls.append("start")

    async def stop(self):
        self.calls.append("stop")

    async def submit(self, image):
        if self.full:
            raise StubBusy
        return ("glass", 0.9)


def test_batching_mode_uses_the_batcher_and_says_busy(monkeypatch):
    monkeypatch.setattr(main, "MODE", "batching")
    monkeypatch.setattr(main, "Batcher", StubBatcher, raising=False)
    monkeypatch.setattr(main, "Busy", StubBusy, raising=False)
    with TestClient(app) as c:
        batcher = app.state.batcher
        assert batcher.settings == {"max_batch": 8, "max_wait_ms": 5, "max_queue": 64}
        assert c.get("/health").json()["mode"] == "batching"
        assert post(c, PHOTO.read_bytes()).json() == {"label": "glass", "confidence": 0.9}
        batcher.full = True
        assert post(c, PHOTO.read_bytes()).status_code == 503
    assert batcher.calls == ["start", "stop"]
