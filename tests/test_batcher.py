"""What app/batcher.py has to do. Skipped until that file exists.

    python -m pytest tests/test_batcher.py -k stage1

Stages are in the order to build them; later stages fail until you get there.
The tests use a fake model: it turns the input 7 into ("7", 1.0), so a caller
can tell its own answer from someone else's.
"""

import asyncio
import threading
import time
from pathlib import Path

import httpx
import pytest

from app import main

batcher = pytest.importorskip("app.batcher", reason="app/batcher.py isn't written yet")


class FakeModel:
    def __init__(self):
        self.batches = []
        self.fail_on = None
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def hold(self):
        """Make model calls wait until release is set."""
        self.release.clear()

    def predict_batch(self, inputs):
        self.batches.append(list(inputs))
        self.started.set()
        assert self.release.wait(3), "model was never released: is the event loop blocked?"
        if self.fail_on in inputs:
            raise RuntimeError("model failed")
        return [(str(i), 1.0) for i in inputs]


def run(scenario, **settings):
    """Run `scenario(batcher, model)` with a started batcher, for 5 s at most."""
    model = FakeModel()
    settings = {"max_batch": 4, "max_wait_ms": 50, "max_queue": 100, **settings}

    async def session():
        b = batcher.Batcher(model.predict_batch, **settings)
        await b.start()
        try:
            await asyncio.wait_for(scenario(b, model), 5)
        finally:
            model.release.set()
            await asyncio.wait_for(b.stop(), 2)

    asyncio.run(session())


async def until(condition):
    while not condition():
        await asyncio.sleep(0.001)


def test_stage1_a_lone_request_is_answered_without_waiting_for_others():
    async def scenario(b, model):
        start = time.perf_counter()
        assert await b.submit(7) == ("7", 1.0)
        assert time.perf_counter() - start < 1

    run(scenario)


def test_stage1_each_caller_gets_its_own_answer():
    async def scenario(b, model):
        answers = await asyncio.gather(*(b.submit(i) for i in range(30)))
        assert answers == [(str(i), 1.0) for i in range(30)]

    run(scenario)


def test_stage1_the_event_loop_stays_free_while_the_model_runs():
    async def scenario(b, model):
        model.hold()
        task = asyncio.create_task(b.submit(1))
        await until(model.started.is_set)  # only possible if the loop isn't blocked
        assert not task.done()
        model.release.set()
        assert await task == ("1", 1.0)

    run(scenario)


def test_stage1_only_one_model_call_runs_at_a_time():
    async def scenario(b, model):
        model.hold()
        tasks = [asyncio.create_task(b.submit(i)) for i in range(4)]
        await until(model.started.is_set)
        await asyncio.sleep(0.05)  # time for a second call to start, if it is going to
        assert len(model.batches) == 1
        model.release.set()
        await asyncio.gather(*tasks)

    run(scenario, max_batch=2)


def test_stage1_stop_ends_the_worker():
    async def session():
        b = batcher.Batcher(FakeModel().predict_batch, max_batch=4, max_wait_ms=50, max_queue=100)
        await b.start()
        assert await asyncio.wait_for(b.submit(7), 2) == ("7", 1.0)
        await asyncio.wait_for(b.stop(), 2)
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(session())


def test_stage2_requests_are_grouped_up_to_the_batch_size():
    async def scenario(b, model):
        await asyncio.gather(*(b.submit(i) for i in range(8)))
        assert [len(batch) for batch in model.batches] == [4, 4]

    run(scenario, max_wait_ms=500)


def test_stage2_a_full_batch_does_not_wait_for_the_time_limit():
    async def scenario(b, model):
        start = time.perf_counter()
        await asyncio.gather(*(b.submit(i) for i in range(4)))
        assert time.perf_counter() - start < 1

    run(scenario, max_wait_ms=3000)


def test_stage2_the_time_limit_covers_the_whole_batch():
    # A new request every 60 ms must not keep restarting a 100 ms limit.
    async def scenario(b, model):
        tasks = []
        for i in range(6):
            tasks.append(asyncio.create_task(b.submit(i)))
            await asyncio.sleep(0.06)
        await asyncio.gather(*tasks)
        assert len(model.batches) >= 2

    run(scenario, max_batch=100, max_wait_ms=100)


def test_stage3_a_failed_batch_tells_every_caller_and_the_worker_survives():
    async def scenario(b, model):
        model.fail_on = 2
        answers = await asyncio.gather(*(b.submit(i) for i in range(4)), return_exceptions=True)
        assert [str(a) for a in answers] == ["model failed"] * 4
        assert await b.submit(9) == ("9", 1.0)

    run(scenario)


@pytest.mark.parametrize("model_running", [False, True], ids=["in the queue", "model running"])
def test_stage4_a_cancelled_request_does_not_break_the_others(model_running):
    async def scenario(b, model):
        model.hold()
        tasks = [asyncio.create_task(b.submit(i)) for i in range(3)]
        if model_running:
            await until(model.started.is_set)
        else:
            await asyncio.sleep(0)  # the requests are queued, the batch still open
        tasks[1].cancel()
        await asyncio.sleep(0)
        model.release.set()
        answers = await asyncio.gather(*tasks, return_exceptions=True)
        assert answers[0] == ("0", 1.0) and answers[2] == ("2", 1.0)
        assert isinstance(answers[1], asyncio.CancelledError)
        assert await b.submit(9) == ("9", 1.0)

    run(scenario)


def test_stage4_a_cancelled_request_in_a_failed_batch_does_not_break_the_others():
    async def scenario(b, model):
        model.hold()
        model.fail_on = 2
        tasks = [asyncio.create_task(b.submit(i)) for i in range(3)]
        await until(model.started.is_set)
        tasks[1].cancel()
        await asyncio.sleep(0)
        model.release.set()
        answers = await asyncio.gather(*tasks, return_exceptions=True)
        assert str(answers[0]) == str(answers[2]) == "model failed"
        assert isinstance(answers[1], asyncio.CancelledError)
        assert await b.submit(9) == ("9", 1.0)

    run(scenario)


def test_stage5_a_full_queue_says_busy_at_once():
    async def scenario(b, model):
        model.hold()
        first = asyncio.create_task(b.submit(0))
        await until(model.started.is_set)  # the worker holds request 0
        waiting = [asyncio.create_task(b.submit(i)) for i in (1, 2)]
        await asyncio.sleep(0.01)
        with pytest.raises(batcher.Busy):
            await asyncio.wait_for(b.submit(3), 1)
        model.release.set()
        assert await asyncio.gather(first, *waiting) == [(str(i), 1.0) for i in range(3)]

    run(scenario, max_batch=1, max_queue=2)


def test_stage6_the_api_answers_through_the_batcher(monkeypatch):
    # The real model and the real batcher, started the way the server starts them.
    monkeypatch.setattr(main, "MODE", "batching")
    monkeypatch.setattr(main, "Batcher", batcher.Batcher, raising=False)
    monkeypatch.setattr(main, "Busy", batcher.Busy, raising=False)
    photo = Path(__file__).parent / "fixtures" / "cardboard.jpg"

    async def session():
        transport = httpx.ASGITransport(app=main.app)
        async with (
            main.lifespan(main.app),
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
        ):
            files = {"file": ("photo.jpg", photo.read_bytes())}
            return await asyncio.wait_for(client.post("/predict", files=files), 10)

    response = asyncio.run(session())
    assert response.status_code == 200
    assert response.json()["label"] == "cardboard"
