# VIOLENS Platform

VIOLENS is a video-intelligence platform for **violence detection**, **explainable 3D CNN inference**, **people tracking**, **dataset moderation**, and **usage analytics**. It pairs an Angular 21 dashboard with three FastAPI microservices and offline PyTorch training pipelines.

---

## Repository Structure

```text
violence-detection/
├── frontend/                          # Angular 21 SPA (standalone components, Vitest, i18n, ngx-charts)
├── backend/
│   ├── docker-compose.yml             # Orchestrates the 3 backend services (GPU-enabled)
│   ├── environment.yml                # Shared Conda environment (Python 3.13, CUDA 12.9 / cuDNN 9)
│   ├── violens_auth/                  # Shared installable auth package (JWT, bcrypt, cookies, claims)
│   ├── violens_service/               # Main API (:8000) — auth, users, datasets, credits, history, WebSockets
│   ├── people_tracking_service/       # GPU microservice (:8001) — YOLO tracking + annotated video output
│   └── classification_service/        # GPU microservice (:8002) — 3D CNN ONNX classification + occlusion heatmaps
├── training_ai4risk_mvitv2/           # Offline PyTorch training & ONNX export (MViTv2)
├── training_ai4risk_slowfast_binary/  # Offline PyTorch training & ONNX export (SlowFast)
├── training_ai4risk_x3d_binary/       # Offline PyTorch training & ONNX export (X3D)
├── training_ai4risk_x3dL_binary/      # Offline PyTorch training & ONNX export (X3D-L)
├── training_student_legacy_datasets/  # Legacy student training pipeline
└── training_teacher_legacy_datasets/  # Legacy teacher training pipeline
```

---

## Core Features

- **3D CNN Violence Detection**: Runs binary classification on video clips via ONNX Runtime GPU. Dataset-supplied ONNX models are validated on upload for 5D input `(N, C, T, H, W)`, 2-class output, and a dummy CPU inference pass.
- **Explainable Inference**: Generates occlusion / Grad-CAM-style heatmaps overlaid on the output video, returning prediction metadata via exposed HTTP headers (`X-Predicted-Label`, `X-Confidence`, `X-Predicted-Class-Probability`).
- **People Tracking**: Separate YOLO-based tracking action returning an annotated video and `X-Tracked-People-Count`.
- **Dataset & Model Workflow**: Users can upload unofficial datasets together with custom ONNX models. Admins can review videos, label them as violent/non-violent, exclude clips, validate the attached model against ground-truth labels, and approve or reject datasets.
- **Auth & User Management**: Email/password and Google OAuth login, HTTP-only JWT session cookies, email verification, password reset, admin role assignment, and account banning.
- **Credits & Analytics**: Per-action credit costs, daily credit refresh scheduler, inference history tracking, and admin analytics charts for users, datasets, credits, and storage.
- **Live Updates & i18n**: WebSocket channels for user/dataset updates and `@ngx-translate/core` multilingual UI support.

---

## Architecture & Tech Stack

### Frontend (`frontend/`)
- **Framework**: Angular 21 (standalone components, reactive forms, router)
- **Libraries**: RxJS, `@ngx-translate/core`, `@swimlane/ngx-charts`, `@abacritt/angularx-social-login`
- **Testing / Tooling**: Vitest (`@angular/build:unit-test`), OpenAPI Generator CLI (`core/api/`), Prettier

### Backend (`backend/`)
- **Main API (`violens_service`, port `8000`)**: FastAPI, SQLAlchemy (async), `asyncpg`, PostgreSQL, Alembic, Pydantic Settings, APScheduler, WebSockets, `aioboto3`/`boto3` (S3/R2 presigned URLs & asset storage).
- **People Tracking (`people_tracking_service`, port `8001`)**: FastAPI, Ultralytics YOLO, OpenCV, `ffmpeg`, NVIDIA GPU.
- **Classification (`classification_service`, port `8002`)**: FastAPI, ONNX Runtime GPU, PyTorch / TorchVision, OpenCV, `ffmpeg`, NVIDIA GPU.
- **Shared Auth (`violens_auth/`)**: Shared JWT signing/verification, bcrypt password hashing, and cookie helpers.

---

## Getting Started

### Prerequisites
- **Backend (Docker)**: Docker + Docker Compose, NVIDIA Container Toolkit (for GPU services), PostgreSQL, S3/R2-compatible object storage.
- **Backend (Local)**: Conda (`backend/environment.yml`, Python 3.13) or `pip`/`uv` per service.
- **Frontend**: Node.js + npm.

### 1. Configure Environment Variables

Copy `backend/violens_service/.env.example` to `backend/violens_service/.env` and fill in the values (and provide `.env` files for `classification_service` and `people_tracking_service`). Key variables include:

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | Async PostgreSQL connection string (`postgresql+asyncpg://...`) |
| `MIGRATION_URL` | Sync PostgreSQL connection string used by Alembic (`postgresql+psycopg2://...`) |
| `SECRET_JWT_KEY`, `SECRET_JWT_EMAIL` | JWT signing secrets (required; no fallback default) |
| `ACCESS_TOKEN_TTL_SECONDS` | Shared TTL for both JWT `exp` and cookie `max_age` |
| `GOOGLE_AUTH_CLIENT_ID` | Google OAuth client ID |
| `CLASSIFICATION_SERVICE_URL`, `PEOPLE_TRACKING_SERVICE_URL` | Downstream GPU service URLs |
| `BUCKET_NAME_DATASETS`, `BUCKET_NAME_MODELS`, `ACCOUNT_ID`, `ACCESS_KEY`, `SECRET_AWS_KEY` | S3/R2 storage configuration |
| `DEFAULT_CREDITS` | Daily/initial user credit allowance |
| `MAIL_USERNAME`, `MAIL_PASSWORD` | SMTP credentials for verification/reset emails |

### 2. Run Backend Services

**With Docker Compose:**
```bash
cd backend
docker compose up --build
```
Services listen over HTTPS on:
- `violens-service`: `https://localhost:8000`
- `people-tracking-service`: `https://localhost:8001`
- `classification-service`: `https://localhost:8002`

**Locally (Conda):**
```bash
conda env create -f backend/environment.yml
conda activate violence_detection

# Run each service from its own directory so relative imports resolve:
cd backend/violens_service
python main.py
```

### 3. Database Migrations (Alembic)

```bash
cd backend/violens_service
alembic upgrade head
```
*(Note: Alembic reads `MIGRATION_URL`, not `DATABASE_URL`. See Known Issues below regarding fresh database initialization.)*

### 4. Run Frontend

```bash
cd frontend
npm install
npm start       # Serves HTTPS on https://localhost:4200
```

### 5. Tests & Linting

```bash
# Backend tests (from repo root)
pytest ./backend/violens_service/tests
python backend/violens_service/scripts/run_tests.py   # With branch coverage

# Backend lint
flake8 backend/violens_service

# Frontend unit tests & build
cd frontend
npm test
npm run build
```

---

## Known Biggest Issues

The following critical and high-severity issues were identified through a codebase audit of the **Frontend**, **Backend**, and **Database Schemas**.

### Frontend Issues

1. <u>**Broken environment configuration, hardcoded ephemeral Cloudflare tunnel URL in production, and committed TLS private keys**</u> — `frontend/src/environments/environment.ts` is empty (`{}`), while `app.config.ts` and all 9 HTTP/WebSocket services import `environment.development.ts` directly (bypassing `angular.json` `fileReplacements`). Production builds ship `production: false` and a hardcoded `trycloudflare.com` domain. Local TLS private keys (`frontend/key.pem`, `frontend/ssl/localhost+1-key.pem`) are also tracked in Git.
2. <u>**WebSocket singleton teardown bug and zero reconnection logic**</u> — `DatasetUpdatedService` shares one `socket$` across the app; closing child modals (`EditDatasetItem`, `ReviewDatasetItem`) calls `disconnect()`, permanently killing live updates for the still-mounted parent `InspectDatasets` page. Both WebSocket services swallow errors with `catchError(() => EMPTY)` and never reconnect.
3. <u>**Plaintext password and reset token sent in URL query parameters + broken banned-user login error**</u> — `UsersService.resetPassword()` passes `token` and `newPassword` in `HttpParams` on `PATCH users/reset_password`, exposing credentials in browser history and proxy/server logs. In `login-form.ts`, password login sets `{ accountBanned: false }` instead of `true`, preventing banned users from seeing the ban error.
4. <u>**Redundant `/auth/me` round-trips on every navigation and guard/interceptor race conditions**</u> — `authGuard` is attached to both the parent `MainLayout` route and every child route, triggering uncached `GET /auth/me` calls multiple times per load/navigation and using imperative `router.navigate()` instead of returning a `UrlTree`.
5. <u>**Broken Review Datasets pagination, permanent form lockout on error, and user-ban race condition**</u> — `InspectDatasets.onPageChange()` updates `this.page` without calling `loadDatasets()`. `EditDatasetItem` and `ReviewDatasetItem` never reset `isSubmitted = false` on HTTP errors, permanently disabling submission. `UsersTable` emits `onUserChanged` synchronously before `banUser()` completes, reloading stale data.
6. <u>**Unused generated OpenAPI client with divergent hand-written models and hardcoded magic IDs**</u> — `core/api/` is completely unused while hand-written services duplicate endpoints and diverge from backend schemas (e.g., `DatasetStatus` enum drift; hardcoded action IDs `10`/`20` and status `20`).

### Backend Issues

1. <u>**Forged password-reset JWT account takeover for Google OAuth users, missing ban checks on active sessions, and passwords in query params**</u> — Google OAuth users are created with `hashed_password=""`, making their password-reset HS256 signing key the constant string `"SECRET_JWT_RESET_PASSWORD_"` (`users_service.py`). Because `reset_password()` decodes the token unverified first and neither `reset_password()` nor `login()` checks `auth_provider`, any attacker can forge a reset token for a Google user and take over their account. Additionally, `get_current_user()` / `get_current_admin_user()` never check `user.is_banned`, and `PATCH /users/reset_password` accepts `newPassword` as a URL query parameter.
2. <u>**Unauthenticated internal GPU microservices exposed on host ports + unauthenticated WebSockets**</u> — `docker-compose.yml` publishes `classification-service` (`8002`) and `people-tracking-service` (`8001`) directly on the host with zero authentication (despite `violens_auth/internal_jwt.py` existing), allowing anyone who reaches those ports to bypass auth/credits, exhaust GPUs, and fetch arbitrary R2 keys. Both WebSocket routers (`/datasets_ws/dataset_updated`, `/users_ws/user-updated`) also accept anonymous connections and broadcast updates globally.
3. <u>**Committed TLS private keys baked into Docker images and internal TLS verification disabled**</u> — 8 `.pem` key/cert files are tracked in Git under `backend/` and copied into Docker images. `internal_http_verify` defaults to `False` in `core/config.py` and `classification_client.py`.
4. <u>**TOCTOU race condition on credit deduction and non-atomic history persistence**</u> — `videos_service.py` reads `user.credits` without row locking (`SELECT ... FOR UPDATE`), runs a long GPU inference call, and writes back `user.credits - action.credits` in Python before inserting inference history in a separate commit—allowing concurrent double-spend and lost updates.
5. <u>**Synchronous CPU/GPU/FFmpeg/ONNX work blocking async event loops + per-request ONNX model reloading**</u> — Both GPU services run heavy OpenCV, YOLO, ONNX, and `subprocess.run(ffmpeg)` work directly inside `async def` endpoints, starving the event loop. `classification_service` also re-downloads and rebuilds the ONNX `InferenceSession` on every request despite accepting a cache key.
6. <u>**Broken midnight credit-refresh cron job and unsafe runtime `.env` mutation**</u> — `main.py` schedules `cron_wrapper(users_service: UsersService = Depends(get_users_service))` in APScheduler, which does not resolve FastAPI `Depends`, causing `AttributeError` on every run. `credits_service.py` also rewrites `.env` on disk at runtime without locking or cache invalidation.
7. <u>**Missing DB + R2 rollback coordination, unbounded upload RAM buffering, and temp file leaks**</u> — Failed dataset creation leaves orphaned videos in R2; video uploads buffer entire files into RAM via `await video.read()`; failed model validation leaks up to 500MB temp files; non-streaming GPU endpoints never delete temp/overlay video files.

### Database Schema Issues

1. <u>**Missing `UNIQUE` constraint and index on `users.email` (explicitly dropped in migration)**</u> — `models/user.py` defines `email` without `unique=True` or `index=True`, and migration `c197d056a8f8_bd_refactoring.py` explicitly dropped the unique index `ix_users_email`. Concurrent registrations or case differences can create duplicate accounts, while logins perform full table scans and non-deterministically pick `.first()`.
2. <u>**Soft-delete vs. foreign key violation and missing `ON DELETE` / uniqueness rules on `datasets`, `videos`, and `inference_models`**</u> — `DatasetsRepository.delete()` soft-deletes a dataset (`deleted_at = date.today()`) while keeping `inference_model_id` populated; `_delete_inference_model_if_unassigned()` then counts only non-deleted datasets (`0`) and hard-deletes the `InferenceModel`, triggering a PostgreSQL FK violation because no `ondelete="SET NULL"` exists. None of the 6 FKs specify `ON DELETE` behavior, and `datasets.name` and `videos.path` lack unique constraints.
3. <u>**Broken/incomplete Alembic migration chain and model–migration schema drift**</u> — The root migration (`c197d056a8f8`, `down_revision = None`) starts with `op.drop_table` and `op.alter_column` on pre-existing tables, so `alembic upgrade head` fails on a fresh database. Subsequent migrations omit `datasets_inference_model_id_check`, create an unnamed FK with a broken `downgrade()`, add non-nullable `inference_models.path` without a default, and drift from `models/video.py` (`dataset_id` is `BigInteger` in DB vs. `Integer` in the ORM model).
4. <u>**Non-atomic credit updates and missing non-negative constraints on credit costs/usage**</u> — Credit deductions and bulk grants compute new balances in Python from stale ORM objects instead of atomic SQL updates with row locking. While `users.credits >= 0` is enforced, `inference_actions.credits` and `inference_history.credits_used` lack `>= 0` check constraints.
5. <u>**Missing indexes on all foreign keys and hot filter/sort columns (paired with duplicate primary key indexes)**</u> — PostgreSQL does not auto-index FKs, leaving `videos.dataset_id`, `inference_history.video_id`, `inference_history.user_id`, `datasets.inference_model_id`, and `datasets.created_by_user_id` unindexed alongside hot columns (`inference_history.created_at`, `videos.name`, `datasets.status`, `datasets.deleted_at`). Meanwhile, all 8 models set `primary_key=True, index=True`, creating redundant indexes on every primary key.
6. <u>**Column type mismatches, weak enum constraints, and 1:N vs. 1:1 modeling anomalies**</u> — `videos.duration` and `videos.frame_rate` are `Integer` despite receiving OpenCV `float`s; `videos.is_violent` is nullable while `inference_history_classification.ground_truth` is `NOT NULL`; enum checks (`status > 0`, `action_id <> 0`) allow invalid values; and 1:1 detail FKs (`inference_history_classification.inference_history_id`, `inference_history_people_tracking.inference_history_id`) are not `UNIQUE`.
7. <u>**Repository-level transaction commits splitting multi-step operations and broken queries**</u> — Repositories call `await self.db.commit()` individually (splitting credit deduction from history insertion and per-video edits from dataset updates), `get_users_paged()` paginates with `OFFSET/LIMIT` without `ORDER BY`, and `count_inactive_users()` uses `or_(is_active == False, is_banned == False)` (counting all non-banned active users as inactive).
