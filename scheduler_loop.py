"""
scheduler_loop.py — The background engine loop.

This is the "control plane" of the inference server. It runs as a persistent
asyncio task and continuously:

  1. Waits for requests to appear in the queue.
  2. Collects a batch (respecting timeout and max_batch_size).
  3. Passes the batch through the scheduler to apply ordering policy.
  4. Dispatches the batch to the executor (in a thread pool, so the GPU
     work doesn't block the asyncio event loop).

The loop runs independently of the API layer — this is the key architectural
decision that enables multi-user serving. Requests can arrive at any time
from any number of concurrent HTTP connections; the loop processes them at
the rate the GPU allows.

Thread pool note
────────────────
`asyncio.get_event_loop().run_in_executor(None, fn)` runs `fn` in Python's
default ThreadPoolExecutor. Since the model executor holds the GIL minimally
(most time is in Torch C++ / CUDA), this is safe and avoids blocking the
event loop during long GPU operations.
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

from config import config
from model_executor import ModelExecutor
from queue_manager import RequestQueue
from scheduler import BaseScheduler

logger = logging.getLogger(__name__)


class SchedulerLoop:
    """
    Manages the background processing loop.

    Usage:
        loop = SchedulerLoop(queue, executor, scheduler)
        asyncio.create_task(loop.run())   # start in background
        loop.stop()                       # signal shutdown
    """

    def __init__(
        self,
        queue: RequestQueue,
        executor: ModelExecutor,
        scheduler: BaseScheduler,
        thread_pool: ThreadPoolExecutor = None,
    ):
        self.queue = queue
        self.executor = executor
        self.scheduler = scheduler
        self._thread_pool = thread_pool or ThreadPoolExecutor(max_workers=1)
        self._running = False
        self._batches_processed = 0

    async def run(self) -> None:
        """
        Main loop. Runs forever until stop() is called.

        The loop is deliberately simple:
          - dequeue_batch handles the "wait for work" blocking.
          - select_batch applies scheduling policy.
          - run_in_executor offloads GPU work to a thread.
        """
        self._running = True
        logger.info(
            f"Scheduler loop started — policy={self.scheduler.name}, "
            f"max_batch={config.max_batch_size}, timeout={config.batch_timeout_sec}s"
        )

        loop = asyncio.get_event_loop()

        while self._running:
            try:
                # ── Step 1: Collect a batch from the queue ────────────────
                candidates = await self.queue.dequeue_batch(
                    max_batch_size=config.max_batch_size,
                    timeout=config.batch_timeout_sec,
                )

                if not candidates:
                    continue

                # ── Step 2: Apply scheduling policy ───────────────────────
                # The scheduler may reorder or drop candidates. Any it drops
                # are lost in this demo — production code would re-queue them.
                batch = self.scheduler.select_batch(candidates, config.max_batch_size)

                logger.debug(
                    f"Batch #{self._batches_processed + 1}: "
                    f"{len(candidates)} candidates → {len(batch)} selected"
                )

                # ── Step 3: Execute on GPU (non-blocking) ─────────────────
                # run_in_executor returns a Future; we await it so we don't
                # start the NEXT batch until this one is finished (single GPU).
                await loop.run_in_executor(
                    self._thread_pool,
                    self.executor.execute_batch,
                    batch,
                )

                self._batches_processed += 1

            except asyncio.CancelledError:
                logger.info("Scheduler loop cancelled.")
                break
            except Exception as e:
                logger.exception(f"Unhandled error in scheduler loop: {e}")
                # Don't crash the loop — log and continue serving.
                await asyncio.sleep(0.1)

        logger.info(f"Scheduler loop stopped. Batches processed: {self._batches_processed}")

    def stop(self) -> None:
        self._running = False
