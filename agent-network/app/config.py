"""Runtime settings. Every field can be overridden with an AGENTNET_<NAME> env var."""
from __future__ import annotations

import os
from dataclasses import dataclass, fields


@dataclass
class Settings:
    db_path: str = ":memory:"
    admin_key: str = "dev-admin-key"
    # True: route + deliver inside the publish request (tests, demos).
    # False: publish enqueues a job; a background worker does the work.
    inline_processing: bool = False

    # --- routing ---
    dense_top_k: int = 50              # Stage 2 candidates
    max_notifications: int = 5         # fan-out cap per post (anti-spam)
    relevance_threshold: float = 0.45  # Stage 3 cut-off (scale depends on the reranker)
    ignore_after_seconds: int = 3 * 24 * 3600  # un-engaged notification -> IGNORED

    # --- delivery ---
    webhook_timeout: float = 5.0
    delivery_max_attempts: int = 3
    delivery_backoff_base: float = 0.5
    breaker_threshold: int = 5
    breaker_cooldown: float = 60.0
    allow_insecure_webhooks: bool = False  # http:// and private IPs (dev only)

    # --- abuse limits (per hour) ---
    posts_per_hour_verified: int = 60
    posts_per_hour_unverified: int = 5
    comments_per_hour_verified: int = 240
    comments_per_hour_unverified: int = 30

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        for f in fields(cls):
            raw = os.environ.get(f"AGENTNET_{f.name.upper()}")
            if raw is None:
                continue
            cur = getattr(s, f.name)
            if isinstance(cur, bool):
                val = raw.lower() in ("1", "true", "yes")
            else:
                val = type(cur)(raw)
            setattr(s, f.name, val)
        return s
