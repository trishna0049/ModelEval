# ModelEval

**Budget-aware AI diagnosis and automated remediation of machine learning model failures.**

ModelEval is a full-stack platform for registering datasets and models, monitoring them, diagnosing
why they fail, and closing the loop with active learning, annotation, remediation and experiments.

> **Status: Phase 1 (foundation).** The application shell, API, database connectivity and
> infrastructure are in place. Product modules show empty states and are built in later phases.

---

## Tech stack

| Layer          | Technology                                                    |
| -------------- | ------------------------------------------------------------- |
| Frontend       | React 19, TypeScript, Vite, React Router                      |
| UI             | Tailwind CSS v4, shadcn/ui (Radix), Lucide icons              |
| Backend        | Python 3.12, FastAPI, Pydantic Settings                       |
| Database       | PostgreSQL 16, SQLAlchemy 2.0 (psycopg 3), Alembic migrations |
| Infrastructure | Docker, Docker Compose, nginx (frontend container)            |

## Repository layout

```
ModelEval/
├── backend/
│   ├── app/
│   │   ├── main.py               # App factory: middleware, CORS, routers, lifespan
│   │   ├── core/                 # config (env settings), logging, exceptions, middleware
│   │   ├── db/                   # declarative Base, engine/session, connectivity check
│   │   ├── api/v1/               # versioned routers; endpoints/health.py
│   │   ├── schemas/              # Pydantic request/response models
│   │   └── models/               # SQLAlchemy ORM models (imported for Alembic)
│   ├── alembic/                  # migration environment + versions/
│   ├── tests/                    # pytest suite (unit + DB integration)
│   ├── Dockerfile
│   └── requirements*.txt
├── frontend/
│   ├── src/
│   │   ├── app/                  # router, navigation config (single source of truth)
│   │   ├── components/
│   │   │   ├── layout/           # AppShell, AppSidebar, AppHeader, Brand
│   │   │   ├── common/           # PageHeader, EmptyState, ModulePlaceholder
│   │   │   └── ui/               # shadcn/ui primitives (vendored, unmodified)
│   │   ├── features/
│   │   │   └── system-health/    # readiness polling, context, API status badge
│   │   ├── lib/api/client.ts     # typed fetch wrapper with timeouts + ApiError
│   │   ├── config/env.ts         # build-time env (VITE_*)
│   │   └── pages/                # one component per route
│   ├── Dockerfile                # multi-stage: node build -> nginx
│   └── nginx.conf                # SPA fallback, caching, security headers
├── docker-compose.yml
├── .env.example
└── README.md
```

## Prerequisites

- Docker Desktop (Compose v2), **or** for local development:
- Python 3.12+, Node.js 22+, and a reachable PostgreSQL 16 instance

## Configuration

All configuration comes from environment variables. Nothing secret is hardcoded, and the backend
refuses to start without `POSTGRES_USER`, `POSTGRES_PASSWORD` and `POSTGRES_DB`.

```bash
cp .env.example .env
# then set a strong POSTGRES_PASSWORD
```

| Variable               | Purpose                                                   | Default                   |
| ---------------------- | --------------------------------------------------------- | ------------------------- |
| `APP_ENV`              | `development` \| `test` \| `staging` \| `production`      | `development`             |
| `LOG_LEVEL`            | Root log level                                            | `INFO`                    |
| `CORS_ORIGINS`         | Comma-separated browser origins allowed to call the API   | *(none)*                  |
| `POSTGRES_*`           | Database host, port, user, password, database name        | host `127.0.0.1`, `5432`  |
| `VITE_API_BASE_URL`    | API URL used by the browser (inlined at build time)       | `http://localhost:8000`   |
| `*_HOST_PORT`          | Host ports published by docker compose                    | `5432` / `8000` / `8080`  |

In `production`, the interactive API docs (`/docs`, `/openapi.json`) are disabled.

## Running with Docker Compose

```bash
docker compose up --build -d
docker compose ps            # all three services should become "healthy"
```

| Service  | URL                                  |
| -------- | ------------------------------------ |
| Frontend | http://localhost:8080                |
| API      | http://localhost:8000/api/v1/health  |
| API docs | http://localhost:8000/docs           |

The backend container applies migrations (`alembic upgrade head`) on start. Set
`RUN_MIGRATIONS=false` to disable this. Ports are bound to `127.0.0.1` only.

```bash
docker compose logs -f backend   # follow API logs
docker compose down              # stop (keeps data volume)
docker compose down -v           # stop and delete the database volume
```

## Local development

Start only the database in Docker, then run the API and UI natively with hot reload:

```bash
docker compose up -d db
```

**Backend** (from `backend/`; reads the repo-root `.env`):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

**Frontend** (from `frontend/`):

```bash
npm install
npm run dev        # http://localhost:5173
```

## API

| Method | Path                   | Description                                                       |
| ------ | ---------------------- | ----------------------------------------------------------------- |
| GET    | `/api/v1/health`       | Liveness. Process is up; no dependency checks.                    |
| GET    | `/api/v1/health/ready` | Readiness. Checks PostgreSQL; returns `503` + `degraded` if down. |

Every response carries an `X-Request-ID` header (incoming values are propagated). Errors use one
envelope:

```json
{ "error": { "code": "not_found", "message": "Not Found", "request_id": "…" } }
```

Unhandled exceptions are logged with a stack trace and returned as a generic `internal_error`,
with no internal details exposed to clients.

## Database migrations

```bash
cd backend
alembic revision --autogenerate -m "describe change"   # after adding models in app/models/
alembic upgrade head
alembic downgrade -1
```

New ORM models must be imported in `app/models/__init__.py` so autogenerate can detect them.
The database URL is taken from settings, never from `alembic.ini`.

## Quality checks

```bash
# backend (from backend/)
pytest                      # DB integration tests auto-skip if PostgreSQL is unreachable

# frontend (from frontend/)
npm run typecheck
npm run lint
npm run build
```

## Data

Raw datasets are not committed (see `.gitignore`). Keep local datasets outside version control.
