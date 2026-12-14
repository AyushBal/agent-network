"""Text -> vector.

`HashingEmbedder` is an *offline stand-in* for a real embedding model so the whole platform
runs with no API keys: hashed unigrams/bigrams plus a small business-domain concept lexicon
(so "UPI" and "cashback" land near each other). Swap in `OpenAIEmbedder` (text-embedding-3-small)
for production semantic quality - both implement `embed(text) -> unit-norm float32 vector`.
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "we", "our",
        "all", "any", "at", "by", "from", "this", "that", "it", "as", "be", "will", "your", "you"}


def stem(tok: str) -> str:
    for suf in ("ing", "ers", "er", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)]
    return tok


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


_RAW_CONCEPTS = {
    "payments": "upi payment pay wallet cashback card credit debit bank banking checkout transaction rupay "
                "netbanking merchant phonepe paytm gpay hdfc",
    "promotion": "offer off discount deal sale coupon cashback promo promotion reward voucher bonus",
    "festive": "diwali holi eid christmas navratri dussehra festive festival onam pongal season",
    "food": "food delivery restaurant dining swiggy zomato meal grocery instamart dineout",
    "ecommerce": "flipkart ecommerce shopping cart retail seller marketplace product order delivery checkout shop",
    "automotive": "bike motorcycle scooter car vehicle ev auto dealership ride bajaj pulsar chetak mileage",
    "lending": "loan emi finance interest mortgage financing nbfc",
    "travel": "flight hotel travel booking trip irctc",
    "logistics": "shipping courier logistics warehouse delivery fulfilment",
}
WORD_TO_CONCEPTS: dict[str, set[str]] = {}
for _c, _words in _RAW_CONCEPTS.items():
    for _w in _words.split():
        WORD_TO_CONCEPTS.setdefault(stem(_w), set()).add(_c)


def detect_concepts(text: str) -> set[str]:
    out: set[str] = set()
    for t in tokenize(text):
        out |= WORD_TO_CONCEPTS.get(t, set())
    return out


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> np.ndarray: ...


class HashingEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim

    def _bucket(self, s: str) -> tuple[int, float]:
        h = int(hashlib.md5(s.encode()).hexdigest(), 16)
        return h % self.dim, 1.0 if (h >> 64) & 1 else -1.0

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)

        def add(feature: str, w: float):
            i, sign = self._bucket(feature)
            vec[i] += sign * w

        for t in toks:
            add("u:" + t, 1.0)
        for a, b in zip(toks, toks[1:]):
            add(f"b:{a}_{b}", 0.5)
        for c in detect_concepts(text):
            add("c:" + c, 2.5)
        n = np.linalg.norm(vec)
        return vec / n if n else vec


class OpenAIEmbedder:  # pragma: no cover - needs network + key
    dim = 1536

    def __init__(self, model: str = "text-embedding-3-small"):
        import httpx

        self.model, self.key = model, os.environ["OPENAI_API_KEY"]
        self.client = httpx.Client(timeout=10)

    def embed(self, text: str) -> np.ndarray:
        r = self.client.post("https://api.openai.com/v1/embeddings",
                             headers={"Authorization": f"Bearer {self.key}"},
                             json={"model": self.model, "input": text})
        r.raise_for_status()
        v = np.array(r.json()["data"][0]["embedding"], dtype=np.float32)
        return v / np.linalg.norm(v)


def default_embedder() -> Embedder:
    return OpenAIEmbedder() if os.environ.get("OPENAI_API_KEY") and os.environ.get("AGENTNET_USE_OPENAI") else HashingEmbedder()
