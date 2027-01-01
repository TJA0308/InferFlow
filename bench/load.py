"""Load test: start the server in each mode, send requests, save the numbers.

    python -m bench.load --name baseline --note "plugged in, Balanced power mode"

At concurrency 8, eight clients each send a request, wait for the answer, then
send the next one. Every setup is repeated three times. Each repeat goes through all the
setups, every second one in reverse order, so a laptop that speeds up or slows
down affects them all alike.
"""

import argparse
import asyncio
import csv
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import psutil
import torch

from train import data

OUT = Path("results/bench")
PHOTOS = 32


def load_photos() -> list[bytes]:
    """The same 32 test photos for every run, spread over all classes."""
    root = data.download(Path("data"))
    with open("results/model/split.csv", encoding="utf-8") as f:
        files = [row["file"] for row in csv.DictReader(f) if row["split"] == "test"]
    picks = np.linspace(0, len(files) - 1, PHOTOS).astype(int)
    return [(root / files[i]).read_bytes() for i in picks]


async def send_all(client, photos, total, concurrency):
    """Send `total` requests, at most `concurrency` at once.

    Returns the latency in ms of each success, the error count, and the seconds
    from the first request to the last answer.
    """
    latencies, errors = [], 0
    todo = iter(range(total))

    async def one_client():
        nonlocal errors
        for i in todo:
            start = time.perf_counter()
            try:
                files = {"file": ("photo.jpg", photos[i % len(photos)])}
                response = await client.post("/predict", files=files)
                response.raise_for_status()
            except httpx.HTTPError:
                errors += 1
            else:
                latencies.append((time.perf_counter() - start) * 1000)

    start = time.perf_counter()
    await asyncio.gather(*(one_client() for _ in range(concurrency)))
    return latencies, errors, time.perf_counter() - start


def summarize(latencies, errors, seconds) -> dict:
    """Errors don't count towards requests per second or latency."""
    done = bool(latencies)
    return {
        "requests_per_sec": round(len(latencies) / seconds, 2),
        "p50_ms": round(float(np.percentile(latencies, 50)), 1) if done else None,
        "p95_ms": round(float(np.percentile(latencies, 95)), 1) if done else None,
        "errors": errors,
    }


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """Runs the API in its own process with the given settings."""

    def __init__(self, mode: str, threads: int):
        self.url = f"http://127.0.0.1:{free_port()}"
        env = {**os.environ, "INFERFLOW_MODE": mode, "INFERFLOW_TORCH_THREADS": str(threads)}
        command = [sys.executable, "-m", "uvicorn", "app.main:app", "--log-level", "warning"]
        self.process = subprocess.Popen([*command, "--port", self.url.rsplit(":", 1)[1]], env=env)
        self.expected = {"status": "ok", "mode": mode, "torch_threads": threads}

    def __enter__(self):
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError("The server stopped while starting")
                try:
                    health = httpx.get(f"{self.url}/health", trust_env=False).json()
                except httpx.TransportError:
                    time.sleep(0.2)
                    continue
                if health != self.expected:
                    raise RuntimeError(f"The server has the wrong settings: {health}")
                return self
            raise RuntimeError("The server didn't start within 60 seconds")
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_):
        self.process.terminate()
        self.process.wait()


async def measure(url, photos, levels, requests) -> dict[int, dict]:
    limits = httpx.Limits(max_connections=None)
    async with httpx.AsyncClient(
        base_url=url, timeout=120, limits=limits, trust_env=False
    ) as client:
        results = {}
        for concurrency in levels:
            # The first calls are slower, so warm up and leave them out.
            await send_all(client, photos, max(20, 2 * concurrency), concurrency)
            results[concurrency] = summarize(
                *await send_all(client, photos, requests, concurrency)
            )
        return results


def cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def plugged_in() -> bool | None:
    """None when the machine has no battery to ask about."""
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    return battery.power_plugged if battery else None


def check_power(allow_battery: bool) -> None:
    """Laptops slow down on battery, which would spoil the comparison."""
    if plugged_in() is False and not allow_battery:
        raise SystemExit("Stopped: the laptop is on battery. Plug it in and start again.")


def machine() -> dict:
    return {
        "cpu": cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "plugged_in": plugged_in(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }


def batching_settings() -> dict:
    """What the server uses, set through INFERFLOW_MAX_BATCH and the others."""
    from app import main as server

    return {
        "max_batch": server.MAX_BATCH,
        "max_wait_ms": server.MAX_WAIT_MS,
        "max_queue": server.MAX_QUEUE,
    }


def table(rows: list[dict]) -> str:
    lines = [
        "| Setup | Torch threads | Concurrency | Requests/sec | P50 ms | P95 ms | Errors |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['mode']} | {r['torch_threads']} | {r['concurrency']} | {r['requests_per_sec']} "
            f"| {r['p50_ms']} | {r['p95_ms']} | {r['errors']} |"
        )
    return "\n".join(lines)


def combine(runs: list[dict]) -> list[dict]:
    """Median of the repeats for each setup; errors are added up."""
    setups: dict[tuple, list[dict]] = {}
    for r in runs:
        setups.setdefault((r["torch_threads"], r["mode"], r["concurrency"]), []).append(r)
    rows = []
    for (threads, mode, level), same in sorted(setups.items()):
        row = {"mode": mode, "torch_threads": threads, "concurrency": level}
        for key in ("requests_per_sec", "p50_ms", "p95_ms"):
            values = [r[key] for r in same if r[key] is not None]
            row[key] = round(statistics.median(values), 2) if values else None
        row["errors"] = sum(r["errors"] for r in same)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="baseline", help="name of the results file")
    parser.add_argument("--note", default="", help="anything worth recording, e.g. power mode")
    parser.add_argument("--modes", nargs="+", default=["concurrent", "serial"])
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--requests", type=int, default=300, help="per level, per repeat")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--torch-threads", nargs="+", type=int, default=[1], help="threads per model call"
    )
    parser.add_argument("--allow-battery", action="store_true", help="run on battery anyway")
    args = parser.parse_args()
    check_power(args.allow_battery)

    batching = batching_settings() if "batching" in args.modes else None
    photos = load_photos()
    runs = []
    setups = [(mode, threads) for threads in args.torch_threads for mode in args.modes]
    for repeat in range(1, args.repeats + 1):
        for mode, threads in setups if repeat % 2 else reversed(setups):
            with Server(mode, threads) as server:
                results = asyncio.run(measure(server.url, photos, args.levels, args.requests))
            check_power(args.allow_battery)
            for level, result in results.items():
                setup = {"mode": mode, "torch_threads": threads, "concurrency": level}
                print(f"repeat {repeat}, {setup}: {result}", flush=True)
                runs.append({**setup, "repeat": repeat, **result})

    median = combine(runs)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.name}.json"
    report = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": args.note,
        "machine": machine(),
        "batching": batching,
        "requests_per_level": args.requests,
        "load_test_and_server_share_this_machine": True,
        "median": median,
        "runs": runs,
    }
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nMedian of {args.repeats} repeats\n{table(median)}\n\nSaved {path}")


if __name__ == "__main__":
    main()
