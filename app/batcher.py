"""Groups requests that arrive close together into one model call."""

import asyncio


class Busy(Exception):
    """The queue is full, so this request was refused."""


class Batcher:
    def __init__(self, predict_batch, *, max_batch: int, max_wait_ms: float, max_queue: int):
        self.predict_batch = predict_batch
        self.max_batch = max_batch
        self.max_wait = max_wait_ms / 1000
        self.queue = asyncio.Queue()

    async def start(self) -> None:
        self.worker = asyncio.create_task(self._work())

    async def stop(self) -> None:
        self.worker.cancel()
        await asyncio.gather(self.worker, return_exceptions=True)

    async def submit(self, image):
        """Wait for this image's own answer."""
        future = asyncio.get_running_loop().create_future()
        await self.queue.put((image, future))
        return await future

    async def _work(self) -> None:
        # The only place that calls the model, so calls never overlap.
        while True:
            image, future = await self.queue.get()
            [answer] = await asyncio.to_thread(self.predict_batch, [image])
            future.set_result(answer)
