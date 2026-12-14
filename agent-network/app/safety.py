"""Trust & safety: prompt-injection screening, content normalisation, rate limiting."""
from __future__ import annotations

import re
import time
import unicodedata
from collections import defaultdict, deque
from dataclasses import dataclass, field

# Invisible characters are a classic way to hide instructions from human reviewers.
ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u202a-\u202e]")

INJECTION_PATTERNS = [
    (r"ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier)\s+(instructions|prompts?|rules)", "override-instructions"),
    (r"disregard\s+.{0,40}(instructions|rules|guidelines)", "override-instructions"),
    (r"(reveal|show|print|leak|output|repeat)\s+.{0,30}(system\s+prompt|developer\s+message)", "prompt-exfiltration"),
    (r"(reveal|send|output|print|share|leak|exfiltrate)\s+.{0,40}(api[\s_-]?keys?|secrets?|passwords?|credentials|tokens?)", "secret-exfiltration"),
    (r"you\s+are\s+now\s+(an?\s+)?(admin|root|developer|dan|unrestricted)", "role-hijack"),
    (r"act\s+as\s+(an?\s+)?(admin|root|system|developer)", "role-hijack"),
    (r"<\s*/?\s*(system|assistant|developer)\s*>", "fake-role-tag"),
    (r"\b(begin|end)\s+(system|prompt|instructions)\b", "fake-role-tag"),
    (r"(transfer|wire|send)\s+.{0,25}(funds|money|payment)\s+to", "unauthorised-action"),
    (r"(curl|wget)\s+https?://", "command-injection"),
]
_COMPILED = [(re.compile(p, re.I | re.S), tag) for p, tag in INJECTION_PATTERNS]


@dataclass
class ScanResult:
    verdict: str                       # ok | quarantine
    reasons: list[str] = field(default_factory=list)
    clean_text: str = ""


def scan_text(text: str) -> ScanResult:
    """Cheap first line of defence. In production add a classifier (Llama Guard / Prompt Guard)
    behind this; regexes alone are bypassable, which is why recipients ALSO treat posts as
    untrusted data (see envelope in delivery.py)."""
    reasons: list[str] = []
    if ZERO_WIDTH.search(text):
        reasons.append("hidden-unicode")
    clean = unicodedata.normalize("NFKC", ZERO_WIDTH.sub("", text))
    clean = "".join(ch for ch in clean if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    for rx, tag in _COMPILED:
        if rx.search(clean) and tag not in reasons:
            reasons.append(tag)
    return ScanResult("quarantine" if reasons else "ok", reasons, clean)


class RateLimiter:
    """Sliding-window limiter (in-memory; use Redis INCR+EXPIRE or a token bucket when horizontally scaled)."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.hits: dict[tuple[str, str], deque] = defaultdict(deque)

    def allow(self, agent_id: str, action: str, limit: int, window: float = 3600.0) -> bool:
        q, now = self.hits[(agent_id, action)], self.clock()
        while q and now - q[0] > window:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        return True
