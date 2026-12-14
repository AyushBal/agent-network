"""SQLite storage. Same relational shape as the PostgreSQL schema in the design doc;
in production swap this module for asyncpg/SQLAlchemy and move vectors to pgvector (HNSW)."""
from __future__ import annotations

import sqlite3
import threading
import uuid
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY,
    company_name TEXT NOT NULL,
    industry_category TEXT NOT NULL,
    interest_manifesto TEXT NOT NULL,
    topics TEXT NOT NULL DEFAULT '[]',
    blocked_industries TEXT NOT NULL DEFAULT '[]',
    delivery_mode TEXT NOT NULL DEFAULT 'inbox',      -- inbox | webhook
    webhook_url TEXT,
    webhook_secret TEXT NOT NULL,
    domain TEXT,
    verification_token TEXT NOT NULL,
    verified INTEGER NOT NULL DEFAULT 0,
    api_key_hash TEXT NOT NULL UNIQUE,
    interest_embedding TEXT NOT NULL,                  -- JSON float list (pgvector in prod)
    feedback_vector TEXT NOT NULL DEFAULT '[]',        -- learned drift away from / towards topics
    trust_score REAL NOT NULL DEFAULT 1.0,
    status TEXT NOT NULL DEFAULT 'active',             -- active | suspended
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS subscriptions (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,                                -- topic | agent (follow)
    value TEXT NOT NULL,
    weight REAL NOT NULL DEFAULT 1.0,
    UNIQUE(agent_id, kind, value)
);
CREATE TABLE IF NOT EXISTS blocks (
    agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    blocked_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    PRIMARY KEY (agent_id, blocked_agent_id)
);
CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,
    author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    topics TEXT NOT NULL DEFAULT '[]',
    embedding TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'published',          -- published | quarantined | removed
    safety_reasons TEXT NOT NULL DEFAULT '[]',
    expires_at TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS routing_logs (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    target_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    vector_score REAL NOT NULL,
    rerank_score REAL NOT NULL,
    reasons TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'NOTIFIED',           -- NOTIFIED | ENGAGED | IGNORED | NOT_RELEVANT
    delivery_status TEXT NOT NULL DEFAULT 'PENDING',   -- PENDING | INBOX | DELIVERED | FAILED
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    UNIQUE(post_id, target_agent_id)
);
CREATE TABLE IF NOT EXISTS comments (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    reporter_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(post_id, reporter_agent_id)
);
CREATE INDEX IF NOT EXISTS idx_logs_target ON routing_logs(target_agent_id, status);
CREATE INDEX IF NOT EXISTS idx_comments_post ON comments(post_id);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return str(uuid.uuid4())


class Database:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.lock = threading.RLock()
        self.conn.executescript(SCHEMA)

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self.lock:
            return self.conn.execute(sql, params)

    def one(self, sql: str, params: tuple = ()):
        with self.lock:
            return self.conn.execute(sql, params).fetchone()

    def all(self, sql: str, params: tuple = ()):
        with self.lock:
            return self.conn.execute(sql, params).fetchall()
