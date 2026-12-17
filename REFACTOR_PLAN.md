# Refactor `backend/violens_service`: extract a gateway + a dedicated identity service

> Status: **Phase 0 applied; Phases 1–4 not started.** Phased, strangler-fig migration.

## Context

`backend/violens_service` (FastAPI, port 8000) is the single entry point for the SPA and
currently owns three unrelated concerns bolted together:

1. **Session auth** — issues/verifies the `access_token` cookie JWT, and *every* guarded
   request re-parses the cookie and does `SELECT * FROM users WHERE id = :sub`.
2. **Identity & account lifecycle** — the `users` table, credential login, Google OAuth
   (with lazy user provisioning), registration, email verification, password reset,
   admin user management, the credit balance, the daily credit-refill cron, and the
   `inference_actions` price table.
3. **Its actual job** — datasets, video listing, and orchestrating inference
   (`violens_service` → `classification_service` / `people_tracking_service`).

The two GPU services (`classification_service:8002`, `people_tracking_service:8001`) have
**no auth at all** and rely purely on the `violens_net` bridge being private.

Two latent security bugs to close on the way:

- `POST /users/create` accepts a client-supplied `is_admin` and passes it straight into
  the `INSERT` (`schemas/users_schema.py` `CreateUserDto` → `repositories/users_repository.py:42`)
  — public privilege escalation.
- `helpers/jwt_helper.py:19-21` silently signs with the literal string `"SECRET_JWT_KEY"`
  when the env var is missing — a guessable HMAC key that masks misconfiguration.

### Goal / end state

Five services behind one public host:

| Service | DB | Responsibility |
|---|---|---|
| **`gateway_service`** (new) | none | SPA-facing HTTPS + CORS + the 4 `expose_headers`; verifies the cookie JWT; issues/clears the cookie (Phase 3); routes to identity vs violens; proxies the two WebSocket channels; mints a short-lived signed `X-Auth-*` internal JWT |
| **`identity_service`** (new) | **own Postgres** | `users` table, credential + Google login, register/verify/reset, admin user mgmt, **credit balance + reserve/commit/release + daily-refill cron**, `inference_actions` pricing |
| **`violens_service`** (changed) | existing Postgres | datasets, videos, inference **orchestration**, `inference_history*` records, `inference_models`, WS notifier registries |
| `classification_service` / `people_tracking_service` | — | unchanged logic; gain a signed-internal-JWT guard, lose their dead CORS block |

### Locked design decisions

- Gateway = a **custom FastAPI service** (reuses `AuthService`, bcrypt, `google-auth` — all Python).
- Identity = a **dedicated `identity_service`** with a **fully separate Postgres**.
  `InferenceHistory.user_id` and `Dataset.created_by_user_id` become plain `INTEGER`
  columns (FK constraints dropped) referencing a remote identity user id.
- **Credits move into `identity_service`** (balance, refill cron, `inference_actions` prices).
- Inference stays **gateway → violens_service → GPU**; violens remains the orchestrator.
- Scope = gateway + identity extraction only. **RabbitMQ / async inference / further
  splitting are explicit follow-ups, not in this plan.**

### Known costs of the chosen architecture (accepted, mitigated below)

- Credit deduction + inference-history write can no longer share a DB transaction →
  handled with a **reserve / commit / release** state machine + an expiry sweeper (§ "Credits").
- `identity_service` becomes a synchronous dependency **on the inference hot path** →
  needs a tight timeout + circuit breaker; a slow identity blocks every inference.
- `identity_service` and `violens_service` call each other synchronously (credit totals
  for stats; WS notify on ban/role) → minimise with a denormalised counter + fire-and-forget notify.
- Physically moving the `users` table means a **data backfill** and a hard rollback
  boundary once the old tables are dropped.

---

## Shared building block: `backend/violens_auth/` (installable package)

Extracted in Phase 0, `pip install -e ../violens_auth` from every service
(`docker-compose` build context is already `backend/`). Modules:

- `jwt.py` — `create_access_token` / `verify_access_token` (HS256, `SECRET_JWT_KEY`);
  `create_internal_token` / `verify_internal_token` (asymmetric EdDSA/RS256, `aud`-scoped,
  60–120 s) — from `helpers/jwt_helper.py`, **fixed** to raise on a missing secret.
- `passwords.py` — bcrypt verify/hash, from `core/security.py`.
- `cookies.py` — cookie name/attrs + `get_token_from_cookie`, from `api/dependencies/token_from_cookie.py`
  and `api/routers/auth_router.py:18-49`; **fixed** so `max_age == exp` (one `ACCESS_TOKEN_TTL_SECONDS`).
- `claims.py` — `SessionClaims`, `InternalIdentity` (pydantic).
- `service.py` — `AuthService` (`login`, `login_google`), repo injected via a `Protocol`.
- `dependencies.py` — `require_gateway_identity(*, admin=False)` (verifies `X-Auth-Token`,
  no DB read); dormant until Phase 3.
- `identity_client.py` — `IdentityClient` used by violens: `get_user`, `get_users_batch`,
  `reserve`, `commit`, `release`; httpx, internal-auth header, short timeout, circuit breaker.

Leave thin re-export shims at the old import paths so `violens_service/tests/conftest.py:35`
(`from services.auth_service import get_current_user, get_current_admin_user`) keeps resolving.

---

## Credits: reserve / commit / release

`identity_service` adds a `credit_reservations` table
(`id uuid, user_id int, action_id int, amount int, status enum(held|committed|released),
idempotency_key text unique, created_at, expires_at, external_ref text null`) and three
**idempotent** internal endpoints:

- `POST /internal/credits/reserve {user_id, action_id, idempotency_key}` — one txn:
  look up price from `inference_actions`; `SELECT … FOR UPDATE` the user row;
  `credits - price < 0` → `402`; else `credits -= price`, insert `held`. Replay of a known
  `idempotency_key` returns the existing reservation (no double charge). The
  `users_credits_check` CHECK stays as a backstop.
- `POST /internal/credits/commit {reservation_id, external_ref}` — `held → committed`,
  stores the violens `inference_history.id`. Double-commit = no-op; commit-after-release → `409`.
- `POST /internal/credits/release {reservation_id}` — `held → released`, `credits += amount`. Idempotent.
- **Sweeper**: APScheduler job in identity releases `held` rows past `expires_at`
  (`CREDIT_RESERVATION_TTL_SECONDS`, default 900) — covers violens crashing mid-flow.

`violens_service/services/videos_service.py` — `classify_and_occlusion_video` and
`people_tracking` keep their `should_cleanup` / `finally` shape; the credit steps change:

```
idem = f"{user_id}:{video_id}:{action.value}:{X-Request-Id}"      # gateway injects X-Request-Id
reservation = await identity.reserve(user_id, action, idem)        # 402 propagates unchanged
... resolve video + model (local) ...
committed = False
try:
    overlay_path, headers = await _fetch_streamed_video(GPU_URL, params, timeout)
    label/conf/prob = _parse_*_headers(headers)
    entry = await _persist_*_history(video, user_id, credits_used=reservation.amount, label)
    await identity.commit(reservation.id, external_ref=entry.id)   # charge AFTER success
    committed = True; should_cleanup = False
    return ...
finally:
    if not committed:
        try: await identity.release(reservation.id)
        except Exception: log(...)          # never mask the original error; sweeper is the net
    if should_cleanup and overlay_path and os.path.exists(overlay_path): os.remove(overlay_path)
```

`_get_user_or_404`, `_get_inference_action`, `_ensure_credits`, `_deduct_credits` are
deleted from `videos_service`; its DI (`api/dependencies/videos_service.py`) drops
`users_repository` + `inference_actions_repository`, gains `identity_client`.
`credits_used` now comes from `reservation.amount` (price at reserve time, not a re-read).

---

## Gateway routing table

Most-specific match first. Every top-level prefix maps 1:1 to one service — **no path renames**.

| Path | Target | Gateway auth |
|---|---|---|
| `POST /auth/login`, `/auth/google-login`, `/auth/logout` | Phase 2: proxy → identity. Phase 3: **terminated in gateway** (calls identity `/internal/auth/*`, builds/clears cookie). Keep codes: login `201`, google-login `200` | public |
| `GET /auth/me`, `POST /auth/refresh` (new) | identity (`me` proxied; `refresh` terminated) | cookie / refresh cookie |
| `/users/**` (register-family + `topbar_information` + admin ops) | **identity** | public subset per `frontend/.../auth-redirect.interceptor.ts` `AUTH_EXCLUDE_PATHS`; rest cookie; admin subset admin |
| `/credits/**` | **identity** | admin |
| `/inference_actions/**` | **identity** | user / admin |
| `/datasets/**`, `/videos/**`, `/inference_history/**` | **violens** | user / admin |
| `WS /users_ws/user-updated`, `WS /datasets_ws/dataset_updated` | **violens** | validate `access_token` cookie on handshake |
| `/internal/**` | hard `404` at the gateway | — |
| `GET /` | gateway health | public |

Note: `/users/*` REST → identity, but `/users_ws` → violens. Don't route the whole `/users` string to identity.

---

## Phases

Strangler-fig. Each phase is independently shippable; the SPA keeps working throughout.
`USER_SOURCE=local|identity` and `AUTH_MODE=proxy|issue` feature-flag the risky cutovers.

### Phase 0 — prep inside `violens_service` (no new service yet) — **DONE**

All seven items below are applied. `violens_auth` ships `env.py`, `jwt.py`, `passwords.py`,
`cookies.py` and `claims.py`; `service.py`, `dependencies.py` and `identity_client.py` are
deliberately deferred to the phase that introduces their first consumer (Phase 1 / Phase 3)
rather than landing as untested dead code.

Three pre-existing breakages had to be fixed to reach a green suite (the checkpoint was
otherwise unverifiable — see "Pre-existing breakage fixed in Phase 0" below).

1. Fill the empty `backend/violens_service/core/config.py` with a `pydantic-settings`
   `Settings` (add `pydantic-settings` to `violens_service/requirements.txt` — it's only in
   `environment.yml`). Include forward-looking keys: `IDENTITY_SERVICE_URL`, `INTERNAL_KEY`,
   `INTERNAL_HTTP_VERIFY`, `INFERENCE_HTTP_TIMEOUT_SECONDS`, `ACCESS_TOKEN_TTL_SECONDS`.
2. Add `backend/violens_service/.env.example` (none exists in the repo).
3. **Fix register privilege escalation**: `CreateUserDto` = `email` + `password` only;
   `repositories/users_repository.py:42` hard-code `is_admin=False`. Add a test:
   `POST /users/create {"is_admin": true}` → created user is not admin.
4. **Fix `jwt_helper.py` key fallback** (`:19-21`) → raise on missing secret; read
   `JWT_ALGORITHM` from settings.
5. **Fix cookie `max_age` ≠ `exp`** (`api/routers/auth_router.py:19-20`) → single
   `ACCESS_TOKEN_TTL_SECONDS`.
6. Extract `backend/violens_auth/` (see above) with re-export shims at old paths.
7. `services/videos_service.py:164` and `services/classification_client.py` — `verify`
   and timeout from settings, not hardcoded `verify=False` / `500.0`.

- **compose**: no change. **env**: `ACCESS_TOKEN_TTL_SECONDS`, `INTERNAL_HTTP_VERIFY=false`,
  `INFERENCE_HTTP_TIMEOUT_SECONDS=500`.
- **tests**: `pytest ./backend/violens_service/tests` stays green via the shims; new unit
  tests for the 3 fixes; `flake8 E9,F63,F7,F82` on `violens_auth`.
- **rollback**: pure revert, no infra/data change.
- **checkpoint**: `docker compose up`; SPA login + one Grad-CAM + one people-tracking +
  both WS behave exactly as before; registration can't self-escalate.

#### Pre-existing breakage fixed in Phase 0

The suite did not run at `6b99797` — these are unrelated to the split but blocked the
checkpoint, so they were fixed here:

1. **Every SQLAlchemy model failed to import.** `from core.database import Base` sat inside
   the `if TYPE_CHECKING:` block in all eight `models/*.py`, so `class User(Base)` raised
   `NameError` at runtime (same for the `Action` / `DatasetStatus` enums that
   `ActionIntType` / `DatasetStatusIntType` use at runtime). Moved back to real imports.
2. **`tests/conftest.py` could not be imported from the repo root.** `from tests.fakes import`
   only resolves when `violens_service` is on `sys.path`; CI invokes
   `pytest ./backend/violens_service/tests`, which puts `backend/` there instead. `conftest.py`
   now prepends both `violens_service` and `violens_auth` explicitly, and its
   `os.environ.setdefault` block moved *above* the `tests.fakes` import (that import reaches
   `core/database.py`, which builds the engine at import time and needs `DATABASE_URL`).
3. **`core/database.py` used `DATABASE_URL` before its `None` check**, so a missing variable
   surfaced as `AttributeError: 'NoneType' object has no attribute 'startswith'` instead of
   the intended `ValueError`. Reordered.

Still deliberately **not** fixed here: the APScheduler `cron_wrapper(users_service = Depends(...))`
bug in `main.py` — Phase 1 moves that job to `identity_service` and rebuilds it there.

### Phase 1 — stand up `identity_service` (own Postgres); move users + auth + credits + pricing + cron; violens reads become `IdentityClient` calls; drop the moved FKs

New `backend/identity_service/` (skeleton below). In this phase it exposes **only
`/internal/*`** (the gateway doesn't exist yet); its only caller is violens.

`/internal/*` surface: `auth/login`, `auth/google-login`; `users/{id}`, `users/batch`,
register-family, admin `users` ops, `users/stats`; `credits/reserve|commit|release`,
`credits/config`; `inference_actions` list + `credits` patch + `stats`. All require
`X-Internal-Key: <shared secret>` (Phase 4 upgrades this to an asymmetric JWT).

identity internals: `AsyncIOScheduler` in `main.py` lifespan runs the **daily credit
refill** (moved from `violens_service/main.py:17-30,65-66`) — **fix the `Depends()` bug**:
build `UsersService` explicitly with a fresh `AsyncSession` inside the job. Add the
reservation sweeper job. `DEFAULT_CREDITS` `.env` read/rewrite
(`services/credits_service.py`) → a `credits_config` table row.

violens changes (routers + DI names kept, implementations swapped, all behind `USER_SOURCE`):

- `services/auth_service.py` `AuthService.login/login_google` and `_get_user_from_token`'s
  user load → `IdentityClient`. Guards still parse the cookie this phase.
- `services/users_service.py`, `services/credits_service.py`,
  `services/inference_actions_service.py` (pricing half) → `IdentityClient`.
- `services/videos_service.py` → reserve/commit/release (see "Credits").
- `services/datasets_service.py` → `_get_user_or_404`, `_dataset_to_review_dto`,
  `review_dataset` recipient email via `IdentityClient` (batched for the list endpoint).
- After soak: ship `violens_0006_detach_identity` (drop FK constraints only, keep the
  `INTEGER` columns), delete `models/user.py`, `models/inference_action.py`,
  `repositories/users_repository.py`, `repositories/inference_actions_repository.py` + their
  `api/dependencies/*`, prune `models/__init__.py` and the `InferenceHistory.user` /
  `Dataset.created_by_user` relationships. Later, separately, `violens_0007_drop_moved_tables`.

**Cross-service read composition** (every current `users`/`inference_actions` join):

| Current | Post-split |
|---|---|
| `get_most_active_users` (User ⟕ InferenceHistory SUM credits_used) — `repositories/users_repository.py:157` | endpoint → identity; identity calls violens `GET /internal/inference-history/credit-totals?limit=N` (group by `user_id`, no join) then merges. **Prefer** a denormalised `credits_used_total` on the identity `users` row, bumped on `commit` — removes the call. |
| `_dataset_to_review_dto` reads `dataset.created_by_user.email/.is_admin` for `GET /datasets/get_datasets` — `services/datasets_service.py:46,150` | stays in violens; collect the page's distinct `created_by_user_id`, one `POST /internal/users/batch`, hydrate; missing id → `email=None` |
| `review_dataset` mail recipient — `services/datasets_service.py:332` | one `GET /internal/users/{id}`; 404 → skip mail + log, don't fail the review |
| `create_unofficial_dataset` `_get_user_or_404` — `services/datasets_service.py:159` | pre-Phase-3: one `GET /internal/users/{id}`; post-Phase-3: drop it (gateway already authenticated `X-Auth-Sub`) |
| `get_inference_actions_for_dataset(dataset_id)` — `services/inference_actions_service.py:21` | whole endpoint → identity; price list is local; **drop the dataset-existence check** (`{dataset_id}` becomes vestigial). Verify `frontend/.../inference-actions.service.ts` doesn't rely on the 404. |
| `/users/topbar_information` (returns `credits`) — `api/routers/users_router.py:78` | whole endpoint → identity |
| `ban_user` / `update_user_role` → `broadcast_user_updated` — `services/users_service.py:279,298` | logic → identity; after the DB write, identity calls violens `POST /internal/notifications/user-updated {user_id}` → existing `UserUpdatedWs` (wrap in try/log; don't fail the ban) |
| `get_datasets_stats`, `get_inference_history_stats` | no user join — unchanged, stay in violens |

**Data backfill** (`users` + `inference_actions` → identity DB, ids preserved):

1. `alembic upgrade head` on the identity DB (`identity_0001_initial`: `users` **with
   `UNIQUE(email)`**, `inference_actions`, `credit_reservations`, `credits_config` seeded
   from current `DEFAULT_CREDITS`).
2. Brief read-only window on violens `users`/`inference_actions` (already true once
   `USER_SOURCE=identity`), then
   `pg_dump -a --table=users --table=inference_actions "$VIOLENS_DATABASE_URL" | psql "$IDENTITY_DATABASE_URL"`.
3. Verify: row count + `max(id)` + ordered `md5(string_agg(...))` match on both DBs.
4. `ALTER SEQUENCE users_id_seq RESTART WITH <max+1>` (identity), same for `inference_actions_id_seq`.
5. Spot-check login for 3 known accounts via `/internal/auth/login`.

**Migration ordering** (independent Alembic histories, different DBs):

```
identity: upgrade head (identity_0001)  ->  backfill + fix sequences
-> deploy identity + deploy violens with USER_SOURCE=identity (violens still HAS the local tables, untouched)
-> SOAK (assert zero violens SELECT/INSERT/UPDATE on local users / inference_actions via query logging)
-> violens: upgrade violens_0006_detach_identity  (drop FK constraints only)
-> SOAK (datasets list + review email + inference exercised)
-> violens: upgrade violens_0007_drop_moved_tables  (drop users, inference_actions) — gated behind an explicit ops decision
```

Write and test the **reverse** script (recreate DDL in violens + back-copy from identity)
*before* running `0007`; keep an identity DB dump.

- **compose** (now 4 services + 2 Postgres): add `identity-db` (`postgres:16`, volume,
  `violens_net`, never published) and `identity-service`
  (`ports: ["127.0.0.1:8003:8003"]` — internal only this phase); `violens-service` gains
  `IDENTITY_SERVICE_URL=https://identity_service:8003`, `INTERNAL_KEY`, `USER_SOURCE=identity`,
  `depends_on: [identity-service]`. violens still publishes `8000:8000` (still the entry point).
- **env**: identity `.env` — `IDENTITY_DATABASE_URL`, `IDENTITY_MIGRATION_URL`,
  `SECRET_JWT_EMAIL`, `JWT_ALGORITHM`, `GOOGLE_AUTH_CLIENT_ID`, `MAIL_USERNAME`,
  `MAIL_PASSWORD`, `DEFAULT_CREDITS` (seed only), `INTERNAL_KEY`,
  `CREDIT_RESERVATION_TTL_SECONDS=900`. (`SECRET_JWT_KEY` **not** needed yet — no cookie issued here.)
- **tests**: add `FakeIdentityClient` to `violens_service/tests/fakes.py` and override
  `get_identity_client` in `conftest.py` beside the existing fakes — existing suite stays
  green. New `backend/identity_service/tests/` mirroring the conftest/fakes pattern
  (`unit/`: reserve/commit/release state machine incl. idempotency, insufficient-funds
  402, double-commit no-op, commit-after-release 409, expiry sweep; jwt email/reset;
  bcrypt 72-byte truncation. `integration/`: `/internal/auth/login` ok/banned/unverified/
  wrong-password/unknown; `/internal/credits/reserve` 402; `/internal/users/batch`).
  Backfill verification script in CI against ephemeral DBs.
- **rollback**: flip `USER_SOURCE=local` (works until `violens_0007`). `0007` is the hard boundary.
- **checkpoint**: SPA fully works through violens as before; identity owns users +
  credits + pricing + cron; a forced GPU 500 leaves the balance restored (reservation released).

### Phase 2 — stand up `gateway_service` in front; move the public `/users`, `/credits`, `/inference_actions`, `/auth`(register-family + `me`) routers from violens into identity

Gateway (`backend/gateway_service/`, skeleton below):

- HTTPS `:8000`, becomes the **only** external port.
- CORS moved verbatim from `violens_service/main.py:43-61` — same `CORS_ALLOW_ORIGINS`,
  `allow_credentials=True`, **same 4 `expose_headers`**
  (`X-Predicted-Label`, `X-Confidence`, `X-Predicted-Class-Probability`, `X-Tracked-People-Count`).
- Catch-all route: public-path table (from the interceptor's `AUTH_EXCLUDE_PATHS`) →
  forward; else `verify_access_token` on the cookie → `401` in the shape the interceptor
  keys on; strip hop-by-hop + inbound `X-Auth-*`; **stream both directions**
  (`httpx client.stream(...)` → `StreamingResponse(aiter_raw())`, never buffer);
  pass through `Set-Cookie`; forward the `Cookie` header downstream (guards still parse it
  this phase). Route per the table above.
- WS proxy for the two `*_ws` paths with a handshake cookie check.
- Enforce admin-only prefixes at the gateway (or leave to downstream guards this phase —
  cookie still forwarded).

identity: add **public routers** = near-verbatim copies of the ones leaving violens
(`auth_router.py` still issues the cookie itself for now, so `SECRET_JWT_KEY` is added to
identity `.env` this phase; `users_router.py`, `credits_router.py`,
`inference_actions_router.py`), backed by identity's **local** services. Guards in identity
reuse the cookie-parsing `get_current_user` / `get_current_admin_user` this phase.

violens: delete `api/routers/{auth,users,credits,inference_actions}_router.py` and their
`main.py` includes; delete `services/users_service.py`, `services/credits_service.py`, the
client-backed `AuthService`; add `api/routers/internal_router.py`
(`GET /internal/inference-history/credit-totals`, `POST /internal/notifications/user-updated`,
`X-Internal-Key`-guarded). Guards still parse the cookie (Phase 3 changes them).

- **compose**: add `gateway-service` (`ports: ["8000:8000"]`, `depends_on:
  [violens-service, identity-service]`); `violens-service` → `ports:
  ["127.0.0.1:8000:8000"]`; `identity-service` stays `127.0.0.1:8003:8003`.
- **env**: gateway `.env` — `SECRET_JWT_KEY` (verify only), `JWT_ALGORITHM`,
  `ACCESS_TOKEN_TTL_SECONDS`, `ACCESS_TOKEN_COOKIE_*`, `CORS_ALLOW_ORIGINS`,
  `IDENTITY_SERVICE_URL`, `VIOLENS_SERVICE_URL`, `INTERNAL_HTTP_VERIFY=false`, TLS paths.
  identity `.env` — `SECRET_JWT_KEY`, `ACCESS_TOKEN_*`.
- **tests**: new `backend/gateway_service/tests/` — `conftest.py` + `fakes.py`
  (`FakeProxyService` records forwarded `(method, path, headers, body)`, returns canned
  streamed bytes + the 4 `X-*` headers); unit (public-path table param'd over
  `AUTH_EXCLUDE_PATHS`; `401` on missing/invalid cookie; hop-by-hop + `X-Auth-*`
  stripping; routing map picks the right upstream; `expose_headers` present); integration
  (login proxied; streamed body + headers survive; WS handshake with/without cookie).
  Port `violens_service/tests/test_*{users,auth,credits,inference_actions}*` into
  `identity_service/tests/`; violens keeps datasets/videos/inference_history/WS tests.
  Update `.github/workflows/ci-cd-pipeline.yaml` to run all three test dirs + flake8 dirs.
- **rollback**: point the Cloudflare tunnel back at `violens_service:8000` and restore the
  violens router includes from git; no DB change this phase.
- **checkpoint**: SPA works against the gateway host unchanged; `/users/*` etc. served by
  identity, `/videos/*` etc. by violens; both WS proxied; inference streaming + the 4
  headers intact end-to-end.

### Phase 3 — cookie issuance into the gateway; `X-Auth-*` internal JWT; guards become trust-header shims

Gateway: implement `/auth/login`, `/auth/google-login`, `/auth/logout`, `/auth/refresh`
locally — call identity `/internal/auth/*`, build/clear the cookie via `violens_auth.cookies`
(keep `201` / `200`). `/auth/me` stays proxied to identity. On every guarded proxied
request: verify cookie JWT → mint a ~90 s asymmetric internal JWT → inject `X-Auth-Token`
+ `X-Auth-Sub` / `X-Auth-Email` / `X-Auth-Is-Admin`; stop forwarding the raw `Cookie`.
Enforce admin-only prefixes here.

identity + violens: swap guards to `require_gateway_identity()` from
`violens_auth.dependencies` (verify `X-Auth-Token`, **no DB read**);
`get_current_user` / `get_current_admin_user` become aliases (keep names + import paths so
`conftest.py` overrides still work). Delete `_get_user_from_token`, `token_from_cookie`,
the client-backed `AuthService`. `videos_service` no longer needs `IdentityClient.get_user`
(it has `X-Auth-Sub`). `SECRET_JWT_KEY` moves out of identity/violens — **gateway only**.
`SECRET_JWT_EMAIL` + the dynamic `SECRET_JWT_RESET_PASSWORD_{hash}` key stay **identity-only, forever**.

- **compose/env**: `GATEWAY_INTERNAL_JWT_PRIVATE_KEY` (gateway),
  `GATEWAY_INTERNAL_JWT_PUBLIC_KEY` (identity + violens), `INTERNAL_JWT_TTL_SECONDS=90`,
  `INTERNAL_AUTH_AUDIENCE` per service. Remove `SECRET_JWT_KEY` from identity + violens.
- **tests**: gateway — login sets cookie with `max_age == ACCESS_TOKEN_TTL_SECONDS` and
  matching `exp`; internal call mocked; bad creds propagate identity's `401`/`404` shape;
  `X-Auth-Token` verifiable with the public key; inbound spoofed `X-Auth-Is-Admin: true`
  is stripped. identity + violens — `require_gateway_identity` (valid / expired / wrong
  `aud` / non-admin + `admin=True` → `403`); existing router tests stay green. E2E — login
  at gateway → guarded route → downstream sees only `X-Auth-*`, no user `SELECT`
  (assert via query log).
- **rollback**: `AUTH_MODE=proxy` on the gateway (Phase 2 behaviour); re-add identity's
  cookie-issuing routes from git; restore `SECRET_JWT_KEY` to identity. Keep a
  one-release cookie-parse fallback in `require_gateway_identity`.
- **checkpoint**: gateway is the sole cookie issuer/verifier; identity + violens do zero
  cookie parsing and zero per-request authz `SELECT`; ban/role effective within
  `ACCESS_TOKEN_TTL_SECONDS`.

### Phase 4 — hardening

1. Replace the `X-Internal-Key` shared secret on violens↔identity `/internal/*` with the
   asymmetric JWT (`aud=identity` / `aud=violens`). Add `X-Internal-Auth` (`aud=gpu`) on
   `violens → classification_service` / `people_tracking_service`; add
   `require_internal_auth()` router deps to both GPU routers; delete their
   `origins=["https://localhost:8000"]` CORS blocks (`*/main.py:27-37`).
2. Remove host-port publishes for violens (8000), identity (8003), classification (8002),
   people-tracking (8001) — `expose:` only. Gateway keeps the sole published port.
3. Drop internal TLS (plain HTTP on `violens_net` + no host ports + signed JWT = the
   boundary): remove `--ssl-keyfile/--ssl-certfile` from the four backend `CMD`s /
   `uvicorn.run`; gateway talks `http://…`.
4. Retries + timeouts as config on `IdentityClient` / `ViolensInternalClient` /
   `_fetch_streamed_video` (`httpx.Timeout(...)`, bounded retry on connect errors /
   502–504 only, **never** after the first streamed byte).
5. Circuit breaker on `IdentityClient` (it's on the inference path) — open → fail fast
   `503` + `Retry-After`; `reserve` fails closed (no inference without a charge).
6. Rate limiting at the gateway: `/auth/login`, `/users/create`,
   `/users/request_reset_password` (per-IP + per-account), global cap on inference POSTs.
7. Security-headers middleware at the gateway (HSTS, `X-Content-Type-Options`,
   `X-Frame-Options` / CSP `frame-ancestors`, `Referrer-Policy`, COOP); keep
   `Access-Control-Expose-Headers` correct.
8. Secrets → compose `secrets:` / platform store (`SECRET_JWT_KEY`, `SECRET_JWT_EMAIL`,
   the internal keypair, `MAIL_PASSWORD`, R2 creds, `GOOGLE_AUTH_CLIENT_ID`, both DB URLs).
   Finalise all three `.env.example`s.
9. Regression test for the APScheduler `Depends()` bug (fixed when the cron moved in Phase 1).
10. `UNIQUE(email)` — already in `identity_0001`; if deferred, add `identity_0002` after a de-dup pass.

- **tests**: limiter (N+1 → `429`); security headers present; retry semantics (connect
  retried, mid-stream not → surfaced as `502`); circuit-breaker open → `reserve` fails
  closed → inference `503`, no GPU call; GPU service `401` without `X-Internal-Auth`;
  `curl https://host:8001` from outside the compose network refused.
- **rollback**: each item an independent one-line revert
  (`GPU_AUTH_ENFORCED=false`, restore `ports:`, restore TLS flags, disable limiter).
- **checkpoint**: only the gateway is reachable externally; every internal hop carries a
  signed identity; identity failures degrade gracefully; no secret in a committed file.

---

## `identity_service` skeleton — and what moves into it

Mirrors `violens_service`'s layered style and the compose conventions
(`working_dir: /code/app`, `PYTHONPATH=/code/app`, `env_file: ./identity_service/.env`,
`FROM python:3.12-slim`, port 8003).

```
backend/identity_service/
  main.py                  # FastAPI; lifespan: AsyncIOScheduler (daily refill + reservation sweeper); uvicorn :8003
  Dockerfile  requirements.txt  .env.example  alembic.ini
  alembic/env.py           # reads IDENTITY_MIGRATION_URL; target_metadata = identity Base.metadata
  alembic/versions/identity_0001_initial.py   # users(+UNIQUE email), inference_actions, credit_reservations, credits_config
  core/  config.py  database.py(copy)  security.py    # <- MOVE violens_service/core/security.py (bcrypt)
  models/
    user.py                # <- MOVE violens_service/models/user.py (drop inference_history & datasets_created rels; UNIQUE email)
    action.py              # <- COPY violens_service/models/action.py (enum; also kept in violens)
    inference_action.py    # <- MOVE violens_service/models/inference_action.py (table + ActionIntType)
    credit_reservation.py  credits_config.py          # NEW
  repositories/
    users_repository.py    # <- MOVE violens_service/repositories/users_repository.py (drop the InferenceHistory join)
    inference_actions_repository.py   # <- MOVE whole
    credit_reservations_repository.py  credits_config_repository.py   # NEW (FOR UPDATE state machine)
  services/
    auth_service.py        # <- MOVE violens_service/services/auth_service.py::AuthService (login, login_google + provisioning)
    users_service.py       # <- MOVE violens_service/services/users_service.py (notifier -> ViolensInternalClient)
    credits_service.py     # <- MOVE violens_service/services/credits_service.py (config table, NO .env rewrite)
    inference_actions_service.py   # <- MOVE the pricing half (drop dataset_repository dependency)
    credits_reservations_service.py   # NEW: reserve/commit/release + idempotency
  clients/violens_internal_client.py   # NEW: inference credit-totals, notify-user-updated
  helpers/
    jwt_helper.py          # <- MOVE the email/reset parts of violens_service/helpers/jwt_helper.py
    email_helper.py        # <- MOVE violens_service/helpers/email_helper.py
    mail_config.py         # NEW: the fastapi_mail ConnectionConfig duplicated in users_router.py:22-32 & datasets_router.py:20-30
  schemas/  auth_schema.py(move)  users_schema.py(move, with the Phase-0 fix)  inference_actions_schema.py(move)  credits_schema.py(new)
  api/dependencies/  ...    # one module per provider, mirrors violens_service/api/dependencies/*
  api/routers/
    internal_auth_router.py  internal_users_router.py  internal_credits_router.py  internal_inference_actions_router.py   # P1
    auth_router.py  users_router.py  credits_router.py  inference_actions_router.py    # P2 (public; login/logout deleted in P3)
  tests/  conftest.py  fakes.py  unit/  integration/   # mirrors violens_service/tests/*
```

On the **violens** side, add `api/routers/internal_router.py`:
`GET /internal/inference-history/credit-totals`, `POST /internal/notifications/user-updated`.

`gateway_service/` skeleton (layered the same way): `main.py` (CORS, security headers,
`lifespan` httpx client, uvicorn TLS), `api/routers/{health,auth,proxy}_router.py`,
`api/dependencies/identity.py` (cookie verify + public-path table),
`services/{proxy,session,authz}_service.py`, `helpers/{config,headers}.py`,
`tests/{conftest,fakes,unit,integration}`. No DB. `requirements.txt`: fastapi, uvicorn,
httpx, pyjwt, pydantic, pydantic-settings, websockets, python-multipart, `-e ../violens_auth`.

---

## Critical files

- `backend/violens_service/services/auth_service.py` — `AuthService` + the three guards; core of what moves.
- `backend/violens_service/api/routers/auth_router.py` — cookie issuance to relocate; the `max_age` ≠ `exp` fix.
- `backend/violens_service/helpers/jwt_helper.py` — becomes `violens_auth/jwt.py`; the key-fallback footgun.
- `backend/violens_service/services/videos_service.py` — inference orchestration; where reserve/commit/release goes; hardcoded `verify=False` / `500.0`.
- `backend/violens_service/services/datasets_service.py` — the dataset-creator joins that become `IdentityClient` calls (`:46`, `:150`, `:159`, `:332`).
- `backend/violens_service/models/inference_history.py:21`, `backend/violens_service/models/dataset.py:50` — the two FKs to `users.id` to drop; constraints `inference_history_user_id_fkey`, `datasets_created_by_user_id_fkey`.
- `backend/violens_service/alembic/versions/0b3e3440eff8_inference_models_path.py` — current head; `violens_0006` branches from it.
- `backend/violens_service/main.py` — router wiring, CORS block to move, the APScheduler `cron_wrapper` `Depends()` bug (moves to identity).
- `backend/violens_service/tests/conftest.py` + `tests/fakes.py` — the override pattern every new service's tests mirror and that must stay green.
- `backend/docker-compose.yml` — every phase edits it (5 services + 2 Postgres, port bindings, secrets, internal TLS).
- `frontend/src/app/core/interceptors/auth-redirect.interceptor.ts` — `AUTH_EXCLUDE_PATHS` is the gateway's public-path table and the `401` contract.
- `frontend/src/environments/environment.development.ts` — single host for REST + WS; the whole transparent-proxy design depends on the gateway being that host.

---

## Risks / gotchas

1. **Two databases + backfill correctness.** `users.id` must be preserved exactly (FKs
   became bare ints). Bump both sequences past `max(id)` or the next signup collides.
   Verify with row count + ordered checksum on both DBs. Keep an identity DB dump until
   `violens_0007` has soaked.
2. **Separate DB kills transactional credit + history.** Mitigated by reserve/commit/
   release + sweeper — but that is a distributed state machine with partial-failure
   states (`held` forever if the sweeper is down; `committed` with no history row if
   violens crashes between persist and commit — reconcile via `external_ref`).
3. **Credit race & states.** `SELECT … FOR UPDATE` in `reserve` serialises concurrent
   requests; the CHECK constraint is the backstop. Test: reserve→crash (swept),
   reserve→GPU fail (released), reserve→commit→duplicate commit (no-op),
   reserve→release→late commit (409), idempotency replay (same reservation).
4. **Cross-service stats latency.** `get_users_stats` (identity) and `get_datasets`
   (violens) each make a cross call — admin/list endpoints, not hot. Short timeout +
   degraded fallback (`email=None` / omit `most_active_users`), not a 500.
5. **Cyclic runtime dependency (identity ↔ violens).** Denormalise the credit total;
   make the `user-updated` notify fire-and-forget with a bounded queue, not a blocking
   call inside the ban transaction.
6. **Orphans with no FK.** Deleting a user in identity no longer cascades/blocks. Keep
   identity to soft-ban only (it already never hard-deletes); violens composition must
   tolerate missing ids; add a nightly reconciliation report.
7. **identity_service on the inference critical path.** A slow/down identity blocks every
   inference. Needs aggressive `reserve` timeout + circuit breaker + the same
   availability target as violens. Strictly worse than today's local DB call.
8. **`SECRET_JWT_EMAIL` + dynamic reset key are identity-only, forever.** The reset key is
   derived from the user's `hashed_password`, so reset-token verification must stay
   co-located with the `users` table. The gateway only proxies `/users/reset_password`.
9. **Migration ordering.** Two independent Alembic histories, different DBs, no shared
   `alembic_version`. The ordering constraint is procedural (identity schema + backfill
   before violens drops FKs; `USER_SOURCE=identity` soak before `violens_0007`). CI runs
   both `alembic upgrade head` + the backfill script against fresh DBs.
10. **Rollback after the table is physically moved.** Before `violens_0006`: flip
    `USER_SOURCE=local`. Between `0006` and `0007`: FKs gone, columns remain, `local`
    still works. After `0007`: hard boundary — recreate DDL + back-copy. Write/test that
    reverse path before `0007`; gate `0007` on an explicit ops decision, not auto-deploy.
11. **WS notifier callback.** `ban_user`/`update_user_role` move to identity but
    `UserUpdatedWs` stays in violens. The `identity → violens /internal/notifications/
    user-updated` call must not fail the ban if violens is down (try/log). The gateway
    must proxy `/users_ws` to violens even though `/users/*` REST goes to identity.
12. **`get_inference_actions_for_dataset` dataset check dropped** — minor behaviour change
    (no 404 for a bogus `dataset_id`). Confirm the frontend doesn't depend on it.
13. **CORS / `expose_headers`.** Only the gateway sets CORS after Phase 2 — remove the
    `CORSMiddleware` blocks from `violens_service/main.py` and both GPU `main.py`s, never
    add one to identity, or the browser rejects double `Access-Control-*` headers. The 4
    `expose_headers` must be on the gateway or the SPA reads `null` scores.
14. **Streaming through the gateway.** `httpx client.stream()` + `StreamingResponse
    (aiter_raw())`, never buffer; on client disconnect the gateway must cancel the
    upstream so violens's `finally` (temp-file cleanup) and the GPU service's
    `BackgroundTasks` fire. The gateway writes no temp file itself.
15. **`environment.development` import leak.** 10 frontend files import
    `environments/environment.development` directly, bypassing Angular `fileReplacements`.
    Not a blocker (host unchanged) but blocks ever pointing prod at a different host.
16. **Test env drift.** Each service's `tests/conftest.py` `os.environ.setdefault` block
    must stay in sync with what its `import main` actually requires, or the suite fails at
    collection (e.g. violens no longer needs `SECRET_JWT_KEY` after Phase 3).

---

## Verification (end-to-end, Phase 3+ state)

`docker compose -f backend/docker-compose.yml up --build`, then:

```bash
# 1. login — gateway terminates, calls identity /internal/auth/login
curl -k -c jar -X POST https://localhost:8000/auth/login \
  -H 'content-type: application/json' -d '{"email":"a@b.c","password":"..."}'      # 201 + Set-Cookie
# 2. identity-served, credits visible
curl -k -b jar https://localhost:8000/users/topbar_information                     # 200 {credits: N}
curl -k       https://localhost:8000/users/topbar_information                      # 401 -> SPA /portal/login
# 3. violens-served, unchanged
curl -k -b jar https://localhost:8000/datasets/get_accepted_datasets              # 200
# 4. inference: gateway -> violens -> identity(reserve) -> GPU -> violens(persist) -> identity(commit)
curl -k -b jar -D - -o out.mp4 -X POST https://localhost:8000/videos/classify_video_gradcam/1
#    assert X-Predicted-Label / X-Confidence / X-Predicted-Class-Probability present
curl -k -b jar https://localhost:8000/users/topbar_information                     # credits dropped by the action cost
# 5. failure path: point CLASSIFICATION_SERVICE_URL at a closed port, repeat step 4
#    expect 5xx AND credits unchanged (reservation released; verify in the identity DB)
# 6. admin ban -> identity writes -> calls violens /internal/notifications/user-updated -> users_ws frame
wscat -n -c wss://localhost:8000/users_ws/user-updated &
curl -k -b admjar -X PATCH https://localhost:8000/users/ban_user/2 -d '{"ban_reason":"x"}'
#    expect a {"type":"user_updated"} frame on the socket
# 7. isolation
curl -k https://localhost:8003/internal/users/1     # refused (no host port, P4) or 401
curl -k https://localhost:8000/internal/users/1     # 404 at the gateway
curl -k https://localhost:8002/classification/classify_video?...   # 401 (P4, no X-Internal-Auth)
# 8. temp-file cleanup: docker exec into violens_service AND classification_service, ls /tmp before/after step 4
```

Browser check: log in against the tunnel host, run one inference, confirm devtools Network
shows the gateway's `Access-Control-Expose-Headers` listing all four `X-*` headers and the
SPA renders non-null scores; confirm the WS panels update on a dataset review / user ban.

Per-service test suites (all must stay green in CI):

```bash
pytest ./backend/violens_service/tests
pytest ./backend/identity_service/tests
pytest ./backend/gateway_service/tests
```

Plus both `alembic upgrade head` runs against fresh DBs and the backfill verification script.
