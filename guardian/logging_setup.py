"""Логирование: консоль (с безопасной кодировкой) + ротация файла."""

from __future__ import annotations

import sys
import threading
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

import logging

_configured = False
_lock = threading.Lock()


def setup(log_file: Path | None = None, level: int = logging.INFO, to_file: bool = True) -> logging.Logger:
    global _configured
    logger = logging.getLogger("guardian")
    with _lock:
        if _configured:
            return logger
        logger.setLevel(level)
        logger.propagate = False

        try:
            sys.stdout.reconfigure(errors="replace")  # консоль Windows: не падать на '·' и кириллице
        except (AttributeError, ValueError):
            pass

        console = logging.StreamHandler(stream=sys.stdout)
        console.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", "%H:%M:%S"))
        logger.addHandler(console)

        if to_file and log_file is not None:
            try:
                Path(log_file).parent.mkdir(parents=True, exist_ok=True)
                handler = RotatingFileHandler(log_file, maxBytes=512 * 1024, backupCount=5, encoding="utf-8")
                handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s"))
                logger.addHandler(handler)
            except OSError:
                pass

        _configured = True
    return logger


def get() -> logging.Logger:
    return logging.getLogger("guardian")


def stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")