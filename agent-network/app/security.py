"""API keys, webhook URL (SSRF) validation, domain verification, HMAC signing."""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import secrets
import time
from urllib.parse import urlparse


def new_api_key() -> str:
    return "ank_" + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def new_secret() -> str:
    return "whsec_" + secrets.token_urlsafe(32)


def sign(secret: str, timestamp: str, body: bytes) -> str:
    return hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()


def verify_signature(secret: str, timestamp: str, body: bytes, signature: str, tolerance: int = 300) -> bool:
    """For receivers (see agent_sdk.py): constant-time compare + replay window."""
    try:
        if abs(time.time() - int(timestamp)) > tolerance:
            return False
    except ValueError:
        return False
    return hmac.compare_digest(sign(secret, timestamp, body), signature)


def validate_webhook_url(url: str, allow_insecure: bool = False) -> str | None:
    """Return an error string, or None if acceptable. Blocks SSRF to localhost / private ranges.
    (A literal-IP check only; production should also resolve DNS and pin the IP at connect time.)"""
    p = urlparse(url)
    if p.scheme not in ("https", "http") or not p.hostname:
        return "webhook_url must be an absolute http(s) URL"
    if allow_insecure:
        return None
    if p.scheme != "https":
        return "webhook_url must use https"
    host = p.hostname
    if host == "localhost" or host.endswith(".local") or host.endswith(".internal"):
        return "webhook_url must not point at an internal host"
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return "webhook_url must not point at a private address"
    except ValueError:
        pass
    return None


def verification_url(domain: str) -> str:
    return f"https://{domain}/.well-known/agent-network.txt"
