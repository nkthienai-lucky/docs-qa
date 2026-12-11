# ADR-0006: Reject oversized uploads with 413 in ASGI middleware, before the body is read

- Status: Accepted
- Date: 2026-11-30 (commit `920796e`, PR #2, "feat(api): reject oversized
  uploads at the HTTP layer with 413")
- Evidence: `src/docsqa/api.py` (`UploadSizeLimitMiddleware`,
  `MAX_UPLOAD_BYTES`, `MULTIPART_OVERHEAD_BYTES`), `src/docsqa/uploads.py`
  (`DEFAULT_MAX_BYTES = 30_000_000`, `validate_upload`),
  `tests/test_upload_size_middleware.py`

## Context

`POST /documents` accepts PDF uploads up to 30 MB (`DEFAULT_MAX_BYTES`). The
handler checked the size with `validate_upload`, but only after Starlette had
already spooled the whole multipart body (commit message of `920796e`), so a
client could make the server receive and buffer an arbitrarily large body
before being refused. The API is single-instance with tight container limits
(`mem_limit: 4g` for the API in `compose.vps.yaml`).

## Options considered

1. Keep only the in-handler check (simple, but the body is already buffered).
2. Rely on a reverse proxy's body-size limit (e.g. `client_max_body_size`) —
   the repository ships no proxy, and local/`uv run` use would be unprotected.
3. A pure ASGI middleware in front of the route that inspects
   `Content-Length` and counts streamed bytes.

The commit records the problem with option 1; option 2 is not discussed there
and is listed for comparison.

## Decision

Option 3. `UploadSizeLimitMiddleware` applies only to `POST /documents`:

- a declared `Content-Length` above `MAX_UPLOAD_BYTES` + 64 KiB of multipart
  overhead is answered with **413 without reading the body**;
- a malformed or negative `Content-Length` is answered with 400;
- a body streamed without `Content-Length` is counted chunk by chunk and
  aborted with 413 once it passes the same limit, replacing whatever error the
  application would have produced for the truncated body.

`max_bytes` is passed as a callable so `MAX_UPLOAD_BYTES` stays the single
source of truth; the exact per-file `validate_upload` check in the handler is
unchanged.

## Consequences

- Oversized uploads are refused at the HTTP layer, independent of any proxy.
- Two limits must agree: the middleware's (file limit + 64 KiB overhead) and
  the handler's exact file check; a test pins the middleware default to the
  upload setting.
- A file slightly over 30 MB can still pass the middleware (within the
  64 KiB overhead allowance); the handler's exact check then rejects it.
- Rate limits and quotas are still open work (README "Status"); this bounds
  one request, not request volume.
