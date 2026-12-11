# ADR-0004: Loopback-only host port publishing in Docker Compose

- Status: Accepted
- Date: 2026-11-20 (commit `faf4f1c`, "Prepare private CPU deployment on VPS",
  API `127.0.0.1:8001:8000`); extended to the separate UI service on
  2026-11-22 (`38e1bb1`, `127.0.0.1:7860:7860`)
- Evidence: `compose.vps.yaml`, `src/docsqa/serve.py` (`resolve_bind`),
  `src/docsqa/ui.py` (`DOCSQA_UI_HOST` validation),
  `tests/test_deployment.py`, `tests/test_security_sweep.py`,
  `docs/deployment-vps.md` ("Private access")

## Context

The API has no general user authentication, and auth, rate limits and
quotas for public use are open work (README "Status" and "Runtime API
providers and VPS deployment").
`POST /config` can change provider settings when explicitly enabled. The VPS
also runs another project's services (port 8080 belongs to an existing
chatbot). Inside a container, a server must bind `0.0.0.0` for Docker's port
forwarding to reach it, while a plain `"8000:8000"` publication listens on
every host interface. (That last point is general Docker behaviour; the
repository records the rule, "never change either host publication to
`0.0.0.0` without authenticated ingress, ... and a security review", rather
than a comparison of options.)

## Options considered

1. Publish container ports on all host interfaces and rely on a firewall.
2. Put an authenticating reverse proxy in front of the API in this repository.
3. Publish only on the host loopback interface (`127.0.0.1:host:container`);
   reach the services through SSH port forwarding or an operator-controlled
   gateway; keep PostgreSQL unpublished on the Compose network.

## Decision

Option 3. `compose.vps.yaml` publishes the API as `127.0.0.1:8001:8000` and the
Gradio UI as `127.0.0.1:7860:7860`; the `db` service has no `ports:` entry.
Outside Compose, `resolve_bind()` refuses a non-loopback `HOST` in the local
profile, and the UI bind defaults to `127.0.0.1`. The containers' wildcard bind
(`DOCSQA_UI_HOST=0.0.0.0`, cloud profile `0.0.0.0`) is explicitly documented as
"not permission for public host exposure". Tests assert the exact port strings
so a change has to be deliberate.

## Consequences

- The default deployment is reachable only by someone who can already log in
  to the host; there is no accidental public API.
- Access needs an SSH tunnel or a gateway. The one public exposure so far (the
  UI over HTTPS through the hosting provider's port publishing, behind a
  Gradio login, 2026-11-23) was an explicit operator decision recorded in
  `docs/deployment-vps.md`, not a change to this binding.
- Gradio login holders also hold admin rights, because the UI container
  carries `DOCSQA_ADMIN_TOKEN` (README "Known limitations").
- Authentication, rate limits, CORS policy and quotas for general public use
  remain open work; this decision does not replace them.
