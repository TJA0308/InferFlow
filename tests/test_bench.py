import asyncio

import httpx
import pytest

from bench import load
from bench.load import combine, send_all, summarize


def test_send_all_respects_the_concurrency_and_counts_errors():
    running = most = calls = 0

    async def handler(request):
        nonlocal running, most, calls
        calls += 1
        fail = calls % 5 == 0
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.002)
        running -= 1
        return httpx.Response(503 if fail else 200, json={})

    async def scenario():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await send_all(client, [b"a", b"b"], total=20, concurrency=4)

    latencies, errors, seconds = asyncio.run(scenario())
    assert (calls, most, errors, len(latencies)) == (20, 4, 4, 16)
    assert seconds > 0


def test_errors_do_not_count_as_throughput():
    result = summarize([10.0] * 8, errors=2, seconds=2.0)
    assert result == {"requests_per_sec": 4.0, "p50_ms": 10.0, "p95_ms": 10.0, "errors": 2}
    assert summarize([], errors=3, seconds=1.0)["p95_ms"] is None


def test_combine_takes_the_median_per_setup_and_adds_errors():
    def one(threads, value):
        setup = {"mode": "serial", "torch_threads": threads, "concurrency": 8}
        return {**setup, "requests_per_sec": value, "p50_ms": value, "p95_ms": value, "errors": 1}

    rows = combine([one(1, 1.0), one(4, 50.0), one(1, 9.0), one(1, 2.0)])
    assert [(r["torch_threads"], r["requests_per_sec"], r["errors"]) for r in rows] == [
        (1, 2.0, 3),
        (4, 50.0, 1),
    ]


def test_running_on_battery_stops_the_load_test(monkeypatch):
    monkeypatch.setattr(load, "plugged_in", lambda: False)
    with pytest.raises(SystemExit, match="battery"):
        load.check_power(allow_battery=False)
    load.check_power(allow_battery=True)
    monkeypatch.setattr(load, "plugged_in", lambda: None)  # a desktop
    load.check_power(allow_battery=False)
