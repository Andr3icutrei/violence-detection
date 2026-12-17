# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout

Monorepo with three independent parts:

- `frontend/` — Angular 21 dashboard (standalone components, Vitest).
- `backend/` — three FastAPI microservices (`violens_service`, `classification_service`, `people_tracking_service`) sharing `backend/environment.yml` and `backend/docker-compose.yml`, plus `backend/violens_auth/`, an installable package of shared auth primitives (JWT, bcrypt, the `access_token` cookie, claim models).
- `training_*/` — five offline PyTorch training projects (X3D, SlowFast, MViTv2, and legacy teacher/student pipelines). They produce the ONNX models the platform runs; each has its own `train.py` / `evaluate.py` / `export_onnx.py` and is not imported by the services.

## Backend

### Environment

Python 3.13 via the conda env in `backend/environment.yml` (`conda env create -f backend/environment.yml`, env name `violence_detection`; CUDA 12.9 / cuDNN 9 for the GPU services). Each service also carries a `requirements.txt` + `pyproject.toml` (uv). Docker images build on `python:3.1x-slim` with pip instead.

Every service expects its working directory to be the service folder and imports without a package prefix (`from services...`, `from helpers...`, `from api...`). `docker-compose.yml` sets `PYTHONPATH` and `working_dir` accordingly; when running locally, `cd` into the service directory first.

### Running

Each service is launched with `python main.py` (or `uvicorn main:app ...`) and serves **HTTPS** using the local `key.pem` / `cert.pem`:

| Service | Port | Role |
|---|---|---|
| `violens_service` | 8000 | Main API: auth, users, datasets, credits, inference history, video listing, WebSocket notifiers. Orchestrates the other two services. |
| `people_tracking_service` | 8001 | YOLO tracking pipeline → annotated video + tracked-people count. GPU. |
| `classification_service` | 8002 | Loads 3D CNN ONNX model → binary classification + occlusion/Grad-CAM heatmap overlay. GPU. |

Full stack: `cd backend && docker compose up --build`. Each service reads its own `./<service>/.env` (not committed).

### `violens_service` architecture

Request flow is **router → service → repository → SQLAlchemy model**:

- `api/routers/*` — thin FastAPI routers, one per domain, plus `*_ws_router.py` for WebSocket channels.
- `services/*` — business logic; raise `HTTPException` (sometimes with `detail={"error_code", "message"}`).
- `repositories/*` — all DB access; constructed with an `AsyncSession`.
- `models/*` — SQLAlchemy models on the `Base` from `core/database.py`.
- `schemas/*` — Pydantic request/response DTOs.

Dependency injection lives in `api/dependencies/`: one module per provider, surfaced lazily through `api/dependencies/__init__.py`'s `__getattr__`. Import providers as `from api.dependencies import get_x_service`. A per-request `AsyncSession` comes from `core.database.get_db`.

Auth: JWT in an HTTP-only cookie named `access_token`. Route guards are the `get_current_user` / `get_current_admin_user` dependencies from `services/auth_service.py`. Google OAuth is handled in `AuthService.login_google`. JWT config comes from env: `SECRET_JWT_KEY`, `SECRET_JWT_EMAIL`, `JWT_ALGORITHM`, `ACCESS_TOKEN_TTL_SECONDS` (a single value backing both the cookie `max_age` and the token `exp`). The implementations live in `backend/violens_auth/`; `helpers/jwt_helper.py`, `core/security.py` and `api/dependencies/token_from_cookie.py` are re-export shims kept so existing imports resolve — edit `violens_auth`, not the shims. Signing raises `MissingConfigurationError` when a secret is absent rather than falling back to a default. Typed settings live in `core/config.py` (`get_settings()`, `pydantic-settings`); `.env.example` documents every variable.

Inter-service calls: `services/classification_client.py` (`httpx`, `verify=False` for the self-signed certs) hits `classification_service`. Inference results propagate to the browser via custom response headers exposed through CORS in `main.py`: `X-Predicted-Label`, `X-Confidence`, `X-Predicted-Class-Probability`, `X-Tracked-People-Count`.

Object storage: S3-compatible via `aioboto3`/`boto3` (`helpers/bucket_helper.py`). Datasets and inference models live in buckets (`BUCKET_NAME_DATASETS`, `BUCKET_NAME_MODELS`); the DB stores only paths, and videos are served to the frontend as presigned URLs.

A dataset-supplied ONNX model is validated at upload time by `helpers/model_validation_helper.py`: it must have 5D input `(N, C, T, H, W)`, 2D output with 2 classes, and pass a dummy CPU inference run.

Background jobs: an APScheduler cron in `main.py`'s lifespan runs `update_all_users_credits` daily at midnight (daily credit refresh).

### Database migrations (Alembic)

Run from `backend/violens_service/`. Alembic reads a **separate** env var `MIGRATION_URL` (not `DATABASE_URL`). `core/database.py` normalizes `postgresql://` / `postgresql+psycopg2://` to `postgresql+asyncpg://` at runtime.

```bash
cd backend/violens_service
alembic revision --autogenerate -m "message"
alembic upgrade head
```

### Tests & lint

```bash
# from repo root, with the conda env active (matches CI):
pytest ./backend/violens_service/tests
pytest ./backend/violens_service/tests/test_datasets.py::test_name   # single test
python backend/violens_service/scripts/run_tests.py                  # same + branch coverage
```

`violens_service/tests/conftest.py` overrides every service dependency with fakes from `tests/fakes.py` and drives the app through FastAPI's `TestClient` — no real DB or storage. `from main import app` requires the test process to resolve `violens_service` on the path (CI runs pytest from repo root; `pyproject.toml` sets `testpaths = ["tests"]` for runs started inside the service dir). `classification_service` and `people_tracking_service` have test scaffolding but no CI coverage yet.

Lint (CI, `flake8`): `E9,F63,F7,F82` are hard failures; the rest runs with `--max-complexity=10 --max-line-length=127` and does not fail the build.

CI (`.github/workflows/ci-cd-pipeline.yaml`) runs on push/PR to `main`: conda setup → flake8 → `pytest ./backend/violens_service/tests`. The `deploy` job is a stub.

## Frontend (`frontend/`)

Angular 21, standalone bootstrap: `src/main.ts` → `src/app/app.config.ts` → `src/app/app.routes.ts`.

```bash
cd frontend
npm install
npm start        # ng serve, HTTPS on https://localhost:4200 (certs in frontend/ssl/)
npm run build    # ng build → dist/
npm test         # ng test — Vitest via @angular/build:unit-test, jsdom
```

- **Generated API client**: everything under `src/app/core/api/` is produced by `openapi-generator-cli` 7.20.0 (`openapitools.json`). Treat `core/api/fn/` and `core/api/models/` as generated — regenerate rather than hand-edit.
- **Environments**: `src/environments/environment.development.ts` holds `apiUrl`, `wsUrl` (currently a Cloudflare tunnel domain — update when the backend URL changes) and `googleClientId`. `environment.ts` is `{}`; the production build file-replaces it with the development file, and `app.config.ts` imports `environment.development` directly.
- **Auth**: `core/interceptors/auth-redirect.interceptor.ts` plus `guards/auth-guard.ts`; admin-only routes carry `data: { role: 'admin' }`.
- **Live updates**: WebSocket services `services/dataset_updated/` and `services/user-updated/`.
- **i18n**: `@ngx-translate`, JSON catalogs in `public/assets/i18n/`, default language `en`.
- **Charts**: `@swimlane/ngx-charts` (used across `components/main-layout/stats-page/`).
- **Feature pages** live under `src/app/components/main-layout/` (dashboard, inference, datasets, review-datasets, users, stats); `components/portal-page/` covers login/register/password flows and `components/redirect-widgets/` the verify/reset outcome screens.
- Formatting via `.prettierrc` + `.editorconfig`.
