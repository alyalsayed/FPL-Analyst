"""
FPL Analyst — File-based caching layer.

Stores JSON data on disk with a configurable TTL so that expensive API or
scraping calls are not repeated unnecessarily.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class FileCache:
    """Simple file-system cache backed by JSON files.

    Each entry is stored as a JSON file containing::

        {"timestamp": <epoch_float>, "data": <cached_payload>}

    Entries whose timestamp is older than *ttl_seconds* are treated as
    expired and silently discarded on read.
    """

    def __init__(self, cache_dir: str | Path, ttl_seconds: int) -> None:
        self.cache_dir = Path(cache_dir)
        self.ttl_seconds = ttl_seconds
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.debug("FileCache initialised at '%s' (TTL=%ds)", self.cache_dir, self.ttl_seconds)

    def get(self, key: str) -> Optional[dict]:
        """Retrieve a cached entry."""
        path = self._cache_path(key)
        if not path.exists():
            return None

        try:
            with open(path, "r", encoding="utf-8") as fh:
                entry = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Corrupt cache file '%s': %s — removing", path, exc)
            path.unlink(missing_ok=True)
            return None

        age = time.time() - entry.get("timestamp", 0)
        if age > self.ttl_seconds:
            logger.debug("Cache expired for key '%s' (age=%.0fs)", key, age)
            path.unlink(missing_ok=True)
            return None

        logger.debug("Cache hit for key '%s'", key)
        return entry["data"]

    def set(self, key: str, data: Any) -> None:
        """Store *data* under *key*, overwriting any existing entry."""
        path = self._cache_path(key)
        entry = {
            "timestamp": time.time(),
            "data": data,
        }
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(entry, fh, ensure_ascii=False)
            logger.debug("Cache set for key '%s'", key)
        except OSError as exc:
            logger.warning("Failed to write cache file '%s': %s", path, exc)

    def clear(self) -> None:
        """Remove all cache files from the cache directory."""
        count = 0
        if self.cache_dir.exists():
            for child in self.cache_dir.iterdir():
                if child.is_file() and child.suffix == ".json":
                    child.unlink(missing_ok=True)
                    count += 1
        logger.info("Cleared %d cache file(s) from '%s'", count, self.cache_dir)

    def _cache_path(self, key: str) -> Path:
        """Derive a filesystem-safe path for *key*."""
        safe = re.sub(r"[^a-zA-Z0-9_\-]", "_", key)[:80]
        digest = hashlib.sha256(key.encode()).hexdigest()[:12]
        filename = f"{safe}_{digest}.json"
        return self.cache_dir / filename
