"""
main.py — Server entrypoint.

Run with:
    python main.py

Or directly with uvicorn for more control:
    uvicorn api:app --host 0.0.0.0 --port 8000 --log-level info

Environment variable overrides (see config.py for full list):
    MODEL_NAME=TinyLlama/TinyLlama-1.1B-Chat-v1.0
    QUANTIZATION=fp16          # none | fp16 | int8 | int4
    BATCHING_MODE=continuous   # static | continuous
    SCHEDULER=fifo             # fifo | priority | round_robin
    MAX_BATCH_SIZE=4
    BATCH_TIMEOUT_SEC=0.05
    PORT=8000
"""

import logging
import uvicorn
from config import config

logging.basicConfig(
    level=getattr(logging, config.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host=config.host,
        port=config.port,
        log_level=config.log_level,
        # Single worker — we have one GPU and one executor process.
        # Multi-worker would require a shared queue (Redis/etc) which is out of scope.
        workers=1,
    )
