"""Structured logging: human-readable console + JSON-lines file per stage."""
from __future__ import annotations

import json
import logging
import socket
import sys
import time

from .config import ensure_dir


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if hasattr(record, "extra_fields"):
            payload.update(record.extra_fields)
        return json.dumps(payload, default=str)


def get_logger(stage: str, log_dir: str = "outputs/logs", per_host: bool = False) -> logging.Logger:
    """``per_host`` names the file ``<stage>@<host>.jsonl`` (runs on several machines)."""
    logger = logging.getLogger(f"scc.{stage}")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S"))
    logger.addHandler(ch)
    import os

    # SCC_LOG_SUFFIX: second process on the same host (e.g. ".p2") -> its own log file
    name = f"{stage}@{socket.gethostname()}{os.environ.get('SCC_LOG_SUFFIX', '')}" if per_host else stage
    fh = logging.FileHandler(ensure_dir(log_dir) / f"{name}.jsonl", encoding="utf-8")
    fh.setFormatter(_JsonFormatter())
    logger.addHandler(fh)
    return logger
