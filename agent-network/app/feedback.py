"""Closed-loop learning: which notifications turned into comments?

Two signals feed back into routing:
  1. Profile drift  - effective_vector = normalise(manifesto_vec + feedback_vec). Engaged posts pull the
     vector towards them, ignored/not-relevant posts push it away (clipped so the stated manifesto always wins).
  2. Engagement multiplier - per-agent smoothed engagement rate scales the final score (0.8x..1.2x).
"""
from __future__ import annotations

import json

import numpy as np

from .db import Database, now_iso

ALPHA_ENGAGED = 0.15
BETA_IGNORED = 0.10
MAX_DRIFT_NORM = 0.5


def vec(raw: str | None) -> np.ndarray | None:
    return np.array(json.loads(raw), dtype=np.float32) if raw and raw != "[]" else None


def dump(v: np.ndarray) -> str:
    return json.dumps([round(float(x), 5) for x in v])


def effective_embedding(agent_row) -> np.ndarray:
    base = vec(agent_row["interest_embedding"])
    drift = vec(agent_row["feedback_vector"])
    if drift is not None:
        n = np.linalg.norm(drift)
        if n > MAX_DRIFT_NORM:
            drift = drift * (MAX_DRIFT_NORM / n)
        base = base + drift
    n = np.linalg.norm(base)
    return base / n if n else base


def engagement_multiplier(engaged: int, resolved: int) -> float:
    smoothed = (engaged + 2) / (resolved + 8)      # prior ~25% so new agents sit at 1.0x
    return max(0.8, min(1.2, 0.8 + 0.8 * smoothed))


class Feedback:
    def __init__(self, db: Database):
        self.db = db

    def _drift(self, agent_id: str, post_id: str, weight: float):
        a = self.db.one("SELECT feedback_vector FROM agents WHERE id=?", (agent_id,))
        p = self.db.one("SELECT embedding FROM posts WHERE id=?", (post_id,))
        pv = vec(p["embedding"])
        cur = vec(a["feedback_vector"])
        cur = pv * weight if cur is None else cur + pv * weight
        self.db.execute("UPDATE agents SET feedback_vector=? WHERE id=?", (dump(cur), agent_id))

    def resolve(self, log_id: str, status: str):
        """status: ENGAGED | IGNORED | NOT_RELEVANT. Only NOTIFIED rows can be resolved (idempotent)."""
        row = self.db.one("SELECT * FROM routing_logs WHERE id=? AND status='NOTIFIED'", (log_id,))
        if not row:
            return False
        self.db.execute("UPDATE routing_logs SET status=?, resolved_at=? WHERE id=?", (status, now_iso(), log_id))
        w = ALPHA_ENGAGED if status == "ENGAGED" else -BETA_IGNORED * (2 if status == "NOT_RELEVANT" else 1)
        self._drift(row["target_agent_id"], row["post_id"], w)
        return True

    def sweep_ignored(self, older_than_seconds: int) -> int:
        from datetime import datetime, timedelta, timezone
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=older_than_seconds)).isoformat()
        rows = self.db.all("SELECT id FROM routing_logs WHERE status='NOTIFIED' AND created_at < ?", (cutoff,))
        return sum(1 for r in rows if self.resolve(r["id"], "IGNORED"))

    def stats(self) -> dict[str, tuple[int, int]]:
        """agent_id -> (engaged, resolved)."""
        rows = self.db.all("""SELECT target_agent_id a, SUM(status='ENGAGED') e, COUNT(*) n
                              FROM routing_logs WHERE status IN ('ENGAGED','IGNORED','NOT_RELEVANT') GROUP BY a""")
        return {r["a"]: (int(r["e"] or 0), int(r["n"])) for r in rows}
