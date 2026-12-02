from __future__ import annotations
import threading
import time
from fastapi import HTTPException, Request

class RequestRateLimiter:
    def __init__(self, capacity: int = 60, window_seconds: int = 60):
        self.capacity = capacity; self.window = window_seconds
        self._hits: dict[str, list[float]] = {}; self._lock = threading.Lock()
    def check(self, key: str) -> None:
        now = time.monotonic(); threshold = now - self.window
        with self._lock:
            if len(self._hits) > 2048:
                self._hits = {k: [t for t in v if t > threshold] for k, v in self._hits.items() if any(t > threshold for t in v)}
            hits = [t for t in self._hits.get(key, []) if t > threshold]
            if len(hits) >= self.capacity:
                raise HTTPException(status_code=429, detail="Rate limit reached; retry shortly")
            hits.append(now); self._hits[key] = hits

def enforce_rate_limit(request: Request) -> None:
    host = request.client.host if request.client else "unknown"
    request.app.state.rate_limiter.check(host)
