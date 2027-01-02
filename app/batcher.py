"""Groups requests that arrive close together into one model call."""

import asyncio


class Busy(Exception):
    """The queue is full, so this request was refused."""


class Batcher:
    def __init__(self, predict_batch, *, max_batch: int, max_wait_ms: float, max_queue: int):
        self.predict_batch = predict_batch
        self.max_batch = max_batch
        self.max_wait = max_wait_ms / 1000
        self.queue = asyncio.Queue(maxsize=max_queue)

    async def start(self) -> None:
        self.worker = asyncio.create_task(self._work())

    async def stop(self) -> None:
        self.worker.cancel()
        await asyncio.gather(self.worker, return_exceptions=True)

    async def submit(self, image):
        """Wait for this image's own answer."""
        future = asyncio.get_running_loop().create_future()
        try:
            self.queue.put_nowait((image, future))  # fails at once instead of waiting
        except asyncio.QueueFull:
            raise Busy from None
        return await future

    async def _work(self) -> None:
        # The only place that calls the model, so calls never overlap.
        while True:
            batch = await self._next_batch()
            images = [image for image, _ in batch]
            try:
                answers = await asyncio.to_thread(self.predict_batch, images)
                if len(answers) != len(batch):
                    raise ValueError("The model returned the wrong number of answers")
            except Exception as error:
                # Tell every caller, then carry on with the next batch.
                for _, future in batch:
                    if not future.done():
                        future.set_exception(error)
                continue
            # Answers come back in input order, so each one meets its own future.
            # A cancelled request's future is already done, and setting it again
            # would raise an error that ends the worker.
            for (_, future), answer in zip(batch, answers):
                if not future.done():
                    future.set_result(answer)

    async def _next_batch(self) -> list:
        """Collect requests until the batch is full or the time limit passes."""
        batch = [await self.queue.get()]  # with no requests, wait here
        # Fixed once, so later requests can't keep extending it.
        deadline = asyncio.get_running_loop().time() + self.max_wait
        try:
            async with asyncio.timeout_at(deadline):
                while len(batch) < self.max_batch:
                    batch.append(await self.queue.get())
        except TimeoutError:
            pass  # run what has arrived
        return batch
