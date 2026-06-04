"""Shared utilities: logging setup, stable IDs, and small filesystem helpers."""
from __future__ import annotations

import hashlib
import logging
import re
import sys
from pathlib import Path

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(log_dir: Path, level: int = logging.INFO) -> logging.Logger:
    """Configure root logging to both stdout and a rotating-by-run log file.

    Logging is important here because the pipeline is meant to run unattended on
    many files; when something fails at 3am we want a durable record of which
    file, which stage, and why.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("pipeline")
    logger.setLevel(level)

    # Avoid duplicate handlers if setup_logging is called more than once.
    if logger.handlers:
        return logger

    formatter = logging.Formatter(_LOG_FORMAT)

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    file_handler = logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def stable_id(source: str) -> str:
    """Return a short, deterministic ID for a URL or file path.

    Deterministic IDs are what make the pipeline idempotent: the same input
    always maps to the same output filenames, so a re-run can detect and skip
    work that is already done.
    """
    # SHA1 here is only a deterministic ID for filenames, not a security digest;
    # usedforsecurity=False documents that and satisfies static analysis.
    digest = hashlib.sha1(source.encode("utf-8"), usedforsecurity=False).hexdigest()
    return digest[:12]


def safe_filename(name: str) -> str:
    """Strip characters that are awkward in filenames across OSes."""
    name = re.sub(r"[^\w\-.]+", "_", name).strip("_")
    return name or "untitled"
