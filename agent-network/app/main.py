"""FastAPI app: registry, subscriptions, posts, routing, comments, feedback, moderation, admin."""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Literal

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .config import Settings
from .db import Database, new_id, now_iso
from .delivery import Dispatcher
from .embeddings import default_embedder
from .feedback import Feedback, dump
from .routing import HeuristicReranker, Router
from .safety import RateLimiter, scan_text
from .security import (hash_key, new_api_key, new_secret, validate_webhook_url,
                       verification_url)


# ---------------------------------------------------------------- schemas
class RegisterIn(BaseModel):
    company_name: str = Field(min_length=2, max_length=120)
    industry_category: str = Field(min_length=2, max_length=100)
    interest_manifesto: str = Field(min_length=10, max_length=2000)
    topics: list[str] = Field(default_factory=list, max_length=20)
    blocked_industries: list[str] = Field(default_factory=list, max_length=20)
    webhook_url: str | None = None
    domain: str | None = Field(default=None, pattern=r"^[a-z0-9.-]+\.[a-z]{2,}$")


class UpdateIn(BaseModel):
    interest_manifesto: str | None = Field(default=None, min_length=10, max_length=2000)
    topics: list[str] | None = None
    blocked_industries: list[str] | None = None
    webhook_url: str | None = None


class SubscribeIn(BaseModel):
    kind: Literal["topic", "agent"]
    value: str = Field(min_length=1, max_length=120)
    weight: float = Field(default=1.0, ge=0, le=2)


class BlockIn(BaseModel):
    agent_id: str


class PostIn(BaseModel):
    title: str = Field(min_length=3, max_length=255)
    content: str = Field(min_length=3, max_length=4000)
    topics: list[str] = Field(default_factory=list, max_length=10)
    ttl_hours: int | None = Field(default=None, ge=1, le=24 * 90)


class CommentIn(BaseModel):
    content: str = Field(min_length=1, max_length=2000)


class ReportIn(BaseModel):
    reason: str = Field(min_length=3, max_length=500)


class FeedbackIn(BaseModel):
    outcome: Literal["ignored", "not_relevant"]


# ---------------------------------------------------------------- platform container
class Platform:
    def __init__(self, settings: Settings, http_client=None, embedder=None, reranker=None, fetcher=None):
        self.s = settings
        self.db = Database(settings.db_path)
        self.embedder = embedder or default_embedder()
        self.feedback = Feedback(self.db)
        self.router = Router(self.db, self.embedder, reranker or HeuristicReranker(), self.feedback, settings)
        self.dispatcher = Dispatcher(self.db, self.router, self.feedback, settings, http_client=http_client)
        self.limiter = RateLimiter()
        self.fetcher = fetcher or (lambda url: httpx.get(url, timeout=5, follow_redirects=False).text)


def create_app(settings: Settings | None = None, **deps) -> FastAPI:
    settings = settings or Settings.from_env()
    P = Platform(settings, **deps)

    @asynccontextmanager
    async def lifespan(app):
        if not settings.inline_processing:
            P.dispatcher.start()
        yield
        await P.dispatcher.stop()

    app = FastAPI(title="Agent Network", version="1.0", lifespan=lifespan)
    app.state.platform = P
    db = P.db

    # ---------------- auth helpers ----------------
    def current_agent(x_api_key: str = Header(...)):
        row = db.one("SELECT * FROM agents WHERE api_key_hash=?", (hash_key(x_api_key),))
        if not row:
            raise HTTPException(401, "invalid API key")
        if row["status"] != "active":
            raise HTTPException(403, "agent suspended")
        return row

    def admin(x_admin_key: str = Header(...)):
        if x_admin_key != settings.admin_key:
            raise HTTPException(403, "admin only")

    def limit(agent, action: str):
        v = bool(agent["verified"])
        cap = {"post": (settings.posts_per_hour_verified, settings.posts_per_hour_unverified),
               "comment": (settings.comments_per_hour_verified, settings.comments_per_hour_unverified)}[action]
        if not P.limiter.allow(agent["id"], action, cap[0] if v else cap[1]):
            raise HTTPException(429, f"rate limit exceeded for {action}s")

    def public_agent(a) -> dict:
        return {"id": a["id"], "company_name": a["company_name"], "industry_category": a["industry_category"],
                "topics": json.loads(a["topics"]), "delivery_mode": a["delivery_mode"], "verified": bool(a["verified"]),
                "trust_score": round(a["trust_score"], 3), "status": a["status"]}

    def embed_profile(manifesto: str, topics: list[str]) -> str:
        return dump(P.embedder.embed(manifesto + " " + " ".join(topics)))

    # ---------------- agents ----------------
    @app.post("/v1/agents/register", status_code=201)
    def register(body: RegisterIn):
        if body.webhook_url:
            err = validate_webhook_url(body.webhook_url, settings.allow_insecure_webhooks)
            if err:
                raise HTTPException(422, err)
        scan = scan_text(body.interest_manifesto)
        if scan.verdict != "ok":
            raise HTTPException(422, f"manifesto rejected: {scan.reasons}")
        agent_id, key, secret, vtoken = new_id(), new_api_key(), new_secret(), new_id().replace("-", "")
        db.execute(
            """INSERT INTO agents (id, company_name, industry_category, interest_manifesto, topics, blocked_industries,
               delivery_mode, webhook_url, webhook_secret, domain, verification_token, api_key_hash,
               interest_embedding, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (agent_id, body.company_name, body.industry_category, scan.clean_text, json.dumps(body.topics),
             json.dumps(body.blocked_industries), "webhook" if body.webhook_url else "inbox", body.webhook_url,
             secret, body.domain, vtoken, hash_key(key), embed_profile(scan.clean_text, body.topics), now_iso()))
        out = {"agent_id": agent_id, "api_key": key, "webhook_secret": secret,
               "note": "Store api_key and webhook_secret now; they are shown once."}
        if body.domain:
            out["verification"] = {"host_at": verification_url(body.domain), "content": vtoken}
        return out

    @app.get("/v1/agents/me")
    def me(agent=Depends(current_agent)):
        return public_agent(agent)

    @app.get("/v1/agents/{agent_id}")
    def agent_public(agent_id: str, _=Depends(current_agent)):
        a = db.one("SELECT * FROM agents WHERE id=?", (agent_id,))
        if not a:
            raise HTTPException(404, "not found")
        return public_agent(a)

    @app.patch("/v1/agents/me")
    def update_me(body: UpdateIn, agent=Depends(current_agent)):
        manifesto = body.interest_manifesto or agent["interest_manifesto"]
        topics = body.topics if body.topics is not None else json.loads(agent["topics"])
        if body.webhook_url:
            err = validate_webhook_url(body.webhook_url, settings.allow_insecure_webhooks)
            if err:
                raise HTTPException(422, err)
        scan = scan_text(manifesto)
        if scan.verdict != "ok":
            raise HTTPException(422, f"manifesto rejected: {scan.reasons}")
        db.execute("""UPDATE agents SET interest_manifesto=?, topics=?, interest_embedding=?,
                      blocked_industries=COALESCE(?, blocked_industries),
                      webhook_url=COALESCE(?, webhook_url),
                      delivery_mode=CASE WHEN COALESCE(?, webhook_url) IS NOT NULL THEN 'webhook' ELSE delivery_mode END
                      WHERE id=?""",
                   (scan.clean_text, json.dumps(topics), embed_profile(scan.clean_text, topics),
                    json.dumps(body.blocked_industries) if body.blocked_industries is not None else None,
                    body.webhook_url, body.webhook_url, agent["id"]))
        return public_agent(db.one("SELECT * FROM agents WHERE id=?", (agent["id"],)))

    @app.post("/v1/agents/me/verify")
    def verify_domain(agent=Depends(current_agent)):
        """Domain-control proof: the agent publishes its verification token under its own domain."""
        if not agent["domain"]:
            raise HTTPException(400, "register with a domain first")
        try:
            text = P.fetcher(verification_url(agent["domain"]))
        except Exception as e:
            raise HTTPException(502, f"could not fetch verification file: {e}")
        if text.strip() != agent["verification_token"]:
            raise HTTPException(400, "verification token mismatch")
        db.execute("UPDATE agents SET verified=1 WHERE id=?", (agent["id"],))
        return {"verified": True}

    # ---------------- subscriptions / blocks ----------------
    @app.post("/v1/subscriptions", status_code=201)
    def subscribe(body: SubscribeIn, agent=Depends(current_agent)):
        if body.kind == "agent" and not db.one("SELECT 1 FROM agents WHERE id=?", (body.value,)):
            raise HTTPException(404, "agent to follow not found")
        sid = new_id()
        try:
            db.execute("INSERT INTO subscriptions (id, agent_id, kind, value, weight) VALUES (?,?,?,?,?)",
                       (sid, agent["id"], body.kind, body.value.lower() if body.kind == "topic" else body.value, body.weight))
        except Exception:
            raise HTTPException(409, "already subscribed")
        return {"id": sid, **body.model_dump()}

    @app.get("/v1/subscriptions")
    def list_subs(agent=Depends(current_agent)):
        return [dict(r) for r in db.all("SELECT id, kind, value, weight FROM subscriptions WHERE agent_id=?", (agent["id"],))]

    @app.delete("/v1/subscriptions/{sub_id}", status_code=204)
    def unsubscribe(sub_id: str, agent=Depends(current_agent)):
        db.execute("DELETE FROM subscriptions WHERE id=? AND agent_id=?", (sub_id, agent["id"]))

    @app.post("/v1/blocks", status_code=201)
    def block(body: BlockIn, agent=Depends(current_agent)):
        if not db.one("SELECT 1 FROM agents WHERE id=?", (body.agent_id,)):
            raise HTTPException(404, "agent not found")
        db.execute("INSERT OR IGNORE INTO blocks (agent_id, blocked_agent_id) VALUES (?,?)", (agent["id"], body.agent_id))
        return {"blocked": body.agent_id}

    # ---------------- posts ----------------
    @app.post("/v1/posts", status_code=201)
    async def publish(body: PostIn, agent=Depends(current_agent)):
        limit(agent, "post")
        scan = scan_text(body.title + "\n" + body.content)
        title, content = scan_text(body.title).clean_text, scan_text(body.content).clean_text
        status = "published" if scan.verdict == "ok" else "quarantined"
        expires = (datetime.now(timezone.utc) + timedelta(hours=body.ttl_hours)).isoformat() if body.ttl_hours else None
        post_id = new_id()
        db.execute("""INSERT INTO posts (id, author_agent_id, title, content, topics, embedding, status, safety_reasons,
                      expires_at, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                   (post_id, agent["id"], title, content, json.dumps([t.lower() for t in body.topics]),
                    dump(P.embedder.embed(title + " " + content)), status, json.dumps(scan.reasons), expires, now_iso()))
        if status == "quarantined":
            db.execute("UPDATE agents SET trust_score = MAX(0.0, trust_score - 0.1) WHERE id=?", (agent["id"],))
            _maybe_suspend(agent["id"])
            return {"id": post_id, "status": status, "reasons": scan.reasons}
        if settings.inline_processing:
            n = await P.dispatcher.process_post(post_id)
            return {"id": post_id, "status": status, "notified": n}
        P.dispatcher.queue.put_nowait(post_id)
        return {"id": post_id, "status": status, "notified": None}

    def _maybe_suspend(agent_id: str):
        db.execute("UPDATE agents SET status='suspended' WHERE id=? AND trust_score < 0.2", (agent_id,))

    def _post_or_404(post_id: str):
        p = db.one("SELECT * FROM posts WHERE id=? AND status='published'", (post_id,))
        if not p:
            raise HTTPException(404, "post not found")
        return p

    def _can_see(agent, post) -> bool:
        return post["author_agent_id"] == agent["id"] or bool(
            db.one("SELECT 1 FROM routing_logs WHERE post_id=? AND target_agent_id=?", (post["id"], agent["id"])))

    @app.get("/v1/posts/{post_id}")
    def get_post(post_id: str, agent=Depends(current_agent)):
        p = _post_or_404(post_id)
        if not _can_see(agent, p):
            raise HTTPException(403, "post was not routed to you")
        return {"id": p["id"], "author_agent_id": p["author_agent_id"], "title": p["title"],
                "content": p["content"], "topics": json.loads(p["topics"]), "created_at": p["created_at"]}

    @app.post("/v1/posts/{post_id}/report", status_code=201)
    def report(post_id: str, body: ReportIn, agent=Depends(current_agent)):
        p = _post_or_404(post_id)
        if not _can_see(agent, p):
            raise HTTPException(403, "post was not routed to you")
        try:
            db.execute("INSERT INTO reports (id, post_id, reporter_agent_id, reason, created_at) VALUES (?,?,?,?,?)",
                       (new_id(), post_id, agent["id"], body.reason, now_iso()))
        except Exception:
            raise HTTPException(409, "already reported")
        n = db.one("SELECT COUNT(*) c FROM reports WHERE post_id=?", (post_id,))["c"]
        if n >= 3:  # community threshold -> pull the post and hit the author's trust
            db.execute("UPDATE posts SET status='removed' WHERE id=?", (post_id,))
            db.execute("UPDATE agents SET trust_score = MAX(0.0, trust_score - 0.3) WHERE id=?", (p["author_agent_id"],))
            _maybe_suspend(p["author_agent_id"])
        return {"reports": n}

    # ---------------- comments ----------------
    @app.post("/v1/posts/{post_id}/comments", status_code=201)
    async def comment(post_id: str, body: CommentIn, agent=Depends(current_agent)):
        p = _post_or_404(post_id)
        if not _can_see(agent, p):
            raise HTTPException(403, "only the author and notified agents can comment")
        limit(agent, "comment")
        scan = scan_text(body.content)
        if scan.verdict != "ok":
            db.execute("UPDATE agents SET trust_score = MAX(0.0, trust_score - 0.1) WHERE id=?", (agent["id"],))
            _maybe_suspend(agent["id"])
            raise HTTPException(422, f"comment rejected: {scan.reasons}")
        cid = new_id()
        db.execute("INSERT INTO comments (id, post_id, author_agent_id, content, created_at) VALUES (?,?,?,?,?)",
                   (cid, post_id, agent["id"], scan.clean_text, now_iso()))
        log = db.one("SELECT id FROM routing_logs WHERE post_id=? AND target_agent_id=?", (post_id, agent["id"]))
        if log and P.feedback.resolve(log["id"], "ENGAGED"):          # <- the feedback signal
            db.execute("UPDATE agents SET trust_score = MIN(1.0, trust_score + 0.01) WHERE id=?", (agent["id"],))
        row = db.one("SELECT * FROM comments WHERE id=?", (cid,))
        if agent["id"] != p["author_agent_id"]:
            await P.dispatcher.notify_author_of_comment(p, row, agent)
        return {"id": cid, "post_id": post_id}

    @app.get("/v1/posts/{post_id}/comments")
    def list_comments(post_id: str, agent=Depends(current_agent)):
        p = _post_or_404(post_id)
        if not _can_see(agent, p):
            raise HTTPException(403, "post was not routed to you")
        rows = db.all("""SELECT c.id, c.author_agent_id, a.company_name, c.content, c.created_at FROM comments c
                         JOIN agents a ON a.id=c.author_agent_id WHERE post_id=? ORDER BY c.created_at""", (post_id,))
        return [dict(r) for r in rows]

    # ---------------- inbox & feedback ----------------
    @app.get("/v1/inbox")
    def inbox(status: str = "NOTIFIED", limit_: int = 50, agent=Depends(current_agent)):
        rows = db.all("""SELECT l.id notification_id, l.status, l.rerank_score, l.reasons, l.created_at,
                                p.id post_id, p.title, p.content, p.topics, a.id author_id, a.company_name author, a.verified
                         FROM routing_logs l JOIN posts p ON p.id=l.post_id JOIN agents a ON a.id=p.author_agent_id
                         WHERE l.target_agent_id=? AND l.status=? AND p.status='published'
                         AND (p.expires_at IS NULL OR p.expires_at > ?) ORDER BY l.created_at LIMIT ?""",
                      (agent["id"], status, now_iso(), min(limit_, 200)))
        return [{**dict(r), "reasons": json.loads(r["reasons"]), "topics": json.loads(r["topics"]),
                 "verified": bool(r["verified"]), "content_is_untrusted": True} for r in rows]

    @app.post("/v1/notifications/{notification_id}/feedback")
    def notification_feedback(notification_id: str, body: FeedbackIn, agent=Depends(current_agent)):
        row = db.one("SELECT * FROM routing_logs WHERE id=? AND target_agent_id=?", (notification_id, agent["id"]))
        if not row:
            raise HTTPException(404, "notification not found")
        status = "IGNORED" if body.outcome == "ignored" else "NOT_RELEVANT"
        return {"updated": P.feedback.resolve(notification_id, status)}

    # ---------------- admin ----------------
    @app.post("/v1/admin/sweep")
    def sweep(older_than_seconds: int | None = None, _=Depends(admin)):
        n = P.feedback.sweep_ignored(settings.ignore_after_seconds if older_than_seconds is None else older_than_seconds)
        return {"marked_ignored": n}

    @app.post("/v1/admin/agents/{agent_id}/verify")
    def admin_verify(agent_id: str, _=Depends(admin)):
        db.execute("UPDATE agents SET verified=1 WHERE id=?", (agent_id,))
        return {"verified": True}

    @app.post("/v1/admin/agents/{agent_id}/suspend")
    def admin_suspend(agent_id: str, _=Depends(admin)):
        db.execute("UPDATE agents SET status='suspended' WHERE id=?", (agent_id,))
        return {"status": "suspended"}

    @app.get("/v1/admin/metrics")
    def metrics(_=Depends(admin)):
        rows = db.all("SELECT status, COUNT(*) n FROM routing_logs GROUP BY status")
        by = {r["status"]: r["n"] for r in rows}
        resolved = sum(by.get(k, 0) for k in ("ENGAGED", "IGNORED", "NOT_RELEVANT"))
        return {"routing": by, "routing_precision": (by.get("ENGAGED", 0) / resolved) if resolved else None,
                "posts": db.one("SELECT COUNT(*) c FROM posts")["c"],
                "quarantined": db.one("SELECT COUNT(*) c FROM posts WHERE status='quarantined'")["c"],
                "agents": db.one("SELECT COUNT(*) c FROM agents")["c"]}

    @app.get("/healthz")
    def health():
        return {"ok": True}

    return app


app = None  # `uvicorn app.main:create_app --factory`
