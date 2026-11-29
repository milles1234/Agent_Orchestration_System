"""Redis connection management with transparent in-memory fallback for offline/test environments."""

from datetime import datetime, timezone
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


class InMemoryRedisFallback:
    """Thread-safe in-memory key-value and data-structure store mimicking Redis commands

    when an external Redis server is unreachable.
    """

    def __init__(self) -> None:
        self._strings: Dict[str, str] = {}
        self._hashes: Dict[str, Dict[str, str]] = {}
        self._lists: Dict[str, List[str]] = {}
        self._expiries: Dict[str, float] = {}
        self._lock = threading.Lock()

    def _purge_expired(self, key: str) -> bool:
        if key in self._expiries:
            if time.time() > self._expiries[key]:
                self._strings.pop(key, None)
                self._hashes.pop(key, None)
                self._lists.pop(key, None)
                self._expiries.pop(key, None)
                return True
        return False

    def ping(self) -> bool:
        return True

    def set(self, name: str, value: Any, ex: Optional[int] = None) -> bool:
        with self._lock:
            val_str = value if isinstance(value, str) else str(value)
            self._strings[name] = val_str
            if ex is not None:
                self._expiries[name] = time.time() + ex
            else:
                self._expiries.pop(name, None)
            return True

    def get(self, name: str) -> Optional[str]:
        with self._lock:
            if self._purge_expired(name):
                return None
            return self._strings.get(name)

    def delete(self, *names: str) -> int:
        with self._lock:
            count = 0
            for name in names:
                deleted = False
                if name in self._strings:
                    del self._strings[name]
                    deleted = True
                if name in self._hashes:
                    del self._hashes[name]
                    deleted = True
                if name in self._lists:
                    del self._lists[name]
                    deleted = True
                self._expiries.pop(name, None)
                if deleted:
                    count += 1
            return count

    def exists(self, *names: str) -> int:
        with self._lock:
            count = 0
            for name in names:
                if not self._purge_expired(name):
                    if name in self._strings or name in self._hashes or name in self._lists:
                        count += 1
            return count

    def hset(self, name: str, key: Optional[str] = None, value: Optional[Any] = None, mapping: Optional[Dict[str, Any]] = None) -> int:
        with self._lock:
            self._purge_expired(name)
            if name not in self._hashes:
                self._hashes[name] = {}

            count = 0
            if mapping:
                for k, v in mapping.items():
                    val_str = v if isinstance(v, str) else str(v)
                    self._hashes[name][k] = val_str
                    count += 1
            if key is not None and value is not None:
                val_str = value if isinstance(value, str) else str(value)
                self._hashes[name][key] = val_str
                count += 1
            return count

    def hget(self, name: str, key: str) -> Optional[str]:
        with self._lock:
            if self._purge_expired(name):
                return None
            return self._hashes.get(name, {}).get(key)

    def hgetall(self, name: str) -> Dict[str, str]:
        with self._lock:
            if self._purge_expired(name):
                return {}
            return dict(self._hashes.get(name, {}))

    def rpush(self, name: str, *values: Any) -> int:
        with self._lock:
            self._purge_expired(name)
            if name not in self._lists:
                self._lists[name] = []
            for v in values:
                val_str = v if isinstance(v, str) else str(v)
                self._lists[name].append(val_str)
            return len(self._lists[name])

    def lrange(self, name: str, start: int, end: int) -> List[str]:
        with self._lock:
            if self._purge_expired(name):
                return []
            lst = self._lists.get(name, [])
            if end == -1:
                return list(lst[start:])
            return list(lst[start:end + 1])

    def expire(self, name: str, time_seconds: int) -> bool:
        with self._lock:
            if name in self._strings or name in self._hashes or name in self._lists:
                self._expiries[name] = time.time() + time_seconds
                return True
            return False

    def keys(self, pattern: str = "*") -> List[str]:
        with self._lock:
            all_keys: Set[str] = set()
            for k in list(self._strings.keys()) + list(self._hashes.keys()) + list(self._lists.keys()):
                if not self._purge_expired(k):
                    all_keys.add(k)

            # Simple prefix / suffix pattern matching
            if pattern == "*":
                return list(all_keys)
            elif pattern.endswith("*"):
                prefix = pattern[:-1]
                return [k for k in all_keys if k.startswith(prefix)]
            elif pattern.startswith("*"):
                suffix = pattern[1:]
                return [k for k in all_keys if k.endswith(suffix)]
            return [k for k in all_keys if k == pattern]


def get_redis_client(
    redis_url: Optional[str] = None,
    prefer_in_memory: bool = False,
) -> Any:
    """Return a live Redis client if available; otherwise falls back gracefully

    to an in-memory client.
    """
    if prefer_in_memory:
        return InMemoryRedisFallback()

    url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379/0")

    try:
        import redis
        client = redis.Redis.from_url(
            url,
            decode_responses=True,
            socket_timeout=1.0,
            socket_connect_timeout=1.0,
        )
        # Test connection
        client.ping()
        logger.info(f"Connected to Redis at {url}")
        return client
    except Exception as exc:
        logger.warning(
            f"Unable to connect to Redis ({exc}). Falling back to thread-safe in-memory store."
        )
        return InMemoryRedisFallback()
