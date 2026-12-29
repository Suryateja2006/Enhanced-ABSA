"""Collect overlapping requests for one model forward pass."""

import asyncio


class PredictionBatcher:
    def __init__(self, predict, *, max_batch_size=10, batch_window=0.075, max_pending=40):
        self.predict = predict
        self.max_batch_size = max_batch_size
        self.batch_window = batch_window
        self.pending = asyncio.Queue(maxsize=max_pending)

    async def submit(self, sentence, targets):
        future = asyncio.get_running_loop().create_future()
        self.pending.put_nowait(((sentence, targets), future))
        return await future

    async def run(self):
        loop = asyncio.get_running_loop()
        batch = []
        try:
            while True:
                batch = [await self.pending.get()]
                deadline = loop.time() + self.batch_window
                while len(batch) < self.max_batch_size:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        break
                    try:
                        batch.append(await asyncio.wait_for(self.pending.get(), remaining))
                    except TimeoutError:
                        break

                active = [(request, future) for request, future in batch if not future.done()]
                if not active:
                    continue

                requests, futures = zip(*active)
                try:
                    results = await asyncio.to_thread(self.predict, requests)
                    if len(results) != len(futures):
                        raise RuntimeError("Prediction batch returned the wrong number of results.")
                except Exception as error:
                    for future in futures:
                        if not future.done():
                            future.set_exception(error)
                else:
                    for future, result in zip(futures, results):
                        if not future.done():
                            future.set_result(result)
        finally:
            for _, future in batch:
                future.cancel()
            while not self.pending.empty():
                _, future = self.pending.get_nowait()
                future.cancel()
