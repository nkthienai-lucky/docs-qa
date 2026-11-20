"""Cloudflare Workers AI full-list reranker without local model imports."""

from __future__ import annotations

import math
from urllib.parse import urlsplit, urlunsplit

from . import provider_http
from .store import Hit


class CloudflareRerankError(Exception):
    """Sanitized Cloudflare reranking failure."""


def cloudflare_run_endpoint(host: str, model: str) -> str:
    """Append a Cloudflare model name under an /ai/run base path."""
    try:
        parsed = urlsplit(host)
        path = parsed.path.rstrip("/")
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or "?" in host
            or "#" in host
            or parsed.query
            or parsed.fragment
            or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in host + model)
            or not model
            or not path.endswith("/ai/run")
            or any(c in model for c in ("?", "#", ".."))
        ):
            raise ValueError
        endpoint = urlunsplit(
            (parsed.scheme, parsed.netloc.lower(), f"{path}/{model}", "", "")
        )
    except (ValueError, TypeError):
        raise CloudflareRerankError("invalid reranking endpoint") from None
    return endpoint


class CloudflareReranker:
    def __init__(
        self, host: str, model: str, token: str, timeout: float = 30.0
    ) -> None:
        self.endpoint = cloudflare_run_endpoint(host, model)
        self.model = model
        self.token = token
        self.timeout = timeout

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        if not hits or top_k <= 0:
            return []
        result = None
        try:
            body = provider_http.post_json(
                self.endpoint,
                self.token,
                {
                    "query": query,
                    "contexts": [{"text": h.chunk.text} for h in hits],
                    "top_k": len(hits),
                },
                self.timeout,
            )
            rows = body["result"]["response"]
            if not isinstance(rows, list) or len(rows) != len(hits):
                raise ValueError
            scores = {}
            for row in rows:
                index, score = row["id"], row["score"]
                if (
                    type(index) is not int
                    or not 0 <= index < len(hits)
                    or index in scores
                    or type(score) not in (int, float)
                    or not math.isfinite(score)
                ):
                    raise ValueError
                scores[index] = float(score)
            order = sorted(scores, key=lambda i: (-scores[i], i))[:top_k]
            result = [Hit(chunk=hits[i].chunk, score=scores[i]) for i in order]
        except Exception:  # noqa: BLE001, S110 — upstream errors may contain secrets
            pass
        if result is None:
            raise CloudflareRerankError("reranking provider request failed")
        return result
