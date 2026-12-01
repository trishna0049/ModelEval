# ModelEval

**Budget-aware AI diagnosis and automated remediation of machine learning model failures.**

ModelEval is a full-stack platform for registering datasets and models, monitoring them, diagnosing
why they fail, and closing the loop with active learning, annotation, remediation and experiments.

> **Status: Phase 4 (drift detection & monitoring).** Phase 4 adds statistical drift detection
> (KS, PSI, Jensen-Shannon, chi-square, Page-Hinkley), prediction drift, performance monitoring on
> labelled data and persistent monitoring history. Earlier phases:
> **Phase 3 (model management).** Phase 1: application shell, API, database and
> infrastructure. Phase 2: CSV ingestion, validation, schema inference, profiling, previews and
> target/feature selection. Phase 3: training, evaluation, artifacts, model registry, versions
> and comparison. Other modules show empty states.

---

## Tech stack

| Layer          | Technology                                                    |
| -------------- | ------------------------------------------------------------- |
| Frontend       | React 19, TypeScript, Vite, React Router                      |
| UI             | Tailwind CSS v4, shadcn/ui (Radix), Lucide icons              |
| Backend        | Python 3.12, FastAPI, Pydantic Settings                       |
| ML             | pandas, scikit-learn pipelines, XGBoost, joblib artifacts     |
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
| `DATASET_STORAGE_DIR`  | Where uploaded files are stored (compose: named volume)   | `./storage`               |
| `DATASET_MAX_UPLOAD_MB`| Maximum upload size                                       | `250`                     |
| `DATASET_PREVIEW_MAX_ROWS` / `_MAX_COLUMNS` | Preview window limits               | `100` / `100`             |
| `DATASET_PROFILE_MAX_CELLS` | Rows x columns profiled; larger files use leading rows | `30000000`             |
| `MODEL_STORAGE_DIR`    | Where model artifacts (joblib pipelines) are stored        | `./storage/models`        |
| `MODEL_TRAINING_WORKERS` / `_N_JOBS` | Concurrent training jobs / CPU threads per model | `1` / `2`       |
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

### Datasets

| Method | Path                                  | Description                                                    |
| ------ | ------------------------------------- | -------------------------------------------------------------- |
| POST   | `/api/v1/datasets?filename=x.csv`     | Upload (raw CSV body, `Content-Type: text/csv`); 201/413/415/422 |
| GET    | `/api/v1/datasets?page=&page_size=`   | Paginated upload history, newest first                         |
| GET    | `/api/v1/datasets/overview`           | Totals and recent uploads                                      |
| GET    | `/api/v1/datasets/limits`             | Upload, preview and paging limits                              |
| GET    | `/api/v1/datasets/{id}`               | Metadata and processing status                                 |
| GET    | `/api/v1/datasets/{id}/preview`       | Bounded window: `offset`, `limit`, `column_offset`, `column_limit` |
| GET    | `/api/v1/datasets/{id}/schema`        | Inferred types, identifier and target *suggestions*, selection |
| GET    | `/api/v1/datasets/{id}/profile`       | Data-quality report (per-column stats windowed by column)      |
| PUT    | `/api/v1/datasets/{id}/selection`     | Save target (optional) and feature columns                     |
| DELETE | `/api/v1/datasets/{id}/selection`     | Clear the selection                                            |
| DELETE | `/api/v1/datasets/{id}`               | Delete metadata and stored file                                |

```bash
curl -X POST -H "Content-Type: text/csv" --data-binary @data.csv   "http://localhost:8000/api/v1/datasets?filename=data.csv"
```

Uploads stream straight to `DATASET_STORAGE_DIR/tmp`, are validated in one pass (encoding, delimiter,
header, field counts, duplicate rows), then atomically moved to `datasets/<id>/original.csv` and made
read-only. Profiling runs in the background (status `processing` -> `ready`/`failed`) and its results
are stored in PostgreSQL, so they are computed once per file.

### Models

| Method | Path                                           | Description                                         |
| ------ | ---------------------------------------------- | --------------------------------------------------- |
| GET    | `/api/v1/models/algorithms`                    | Supported algorithms and bounded hyperparameters    |
| GET    | `/api/v1/models/training-options?dataset_id=`  | Suggested task, target, features, time columns      |
| POST   | `/api/v1/models/runs`                          | Queue a training run (202); trains in the background |
| GET    | `/api/v1/models/runs`, `/runs/{id}`            | Runs (paginated, filterable) and run details        |
| GET    | `/api/v1/models/runs/compare?run_id=&run_id=`  | Side-by-side metrics for 2-10 completed runs        |
| DELETE | `/api/v1/models/runs/{id}`                     | Delete an unregistered run and its artifact         |
| GET/POST | `/api/v1/models/registry`                    | Registered models with versions / register a run    |
| DELETE | `/api/v1/models/registry/{id}[/versions/{n}]`  | Remove a model or one version (runs are kept)       |

Training safeguards: rows are split into disjoint train/validation/test sets (random, stratified
or chronological) before anything is fitted; all preprocessing lives in one scikit-learn
`Pipeline` fitted on the training split only; class weights come from training labels; features
that reproduce the target are rejected; test rows duplicating training rows are reported. Metrics
are stored per split, the headline numbers are always the held-out test split, and a model-free
baseline is shown alongside. Seeds, hyperparameters and library versions are recorded per run.

### Monitoring

| Method | Path | Description |
| ------ | ---- | ----------- |
| GET/PUT | `/api/v1/monitoring/config` | Default drift thresholds (runs snapshot the config they used) |
| POST | `/api/v1/monitoring/validate` | Schema compatibility check without running |
| POST | `/api/v1/monitoring/runs` | Queue a monitoring run (202); refused (422) for incompatible schemas |
| GET | `/api/v1/monitoring/runs` | History (paginated; filter by `registered_model_id`, `version`, `status`) |
| GET | `/api/v1/monitoring/runs/{id}` | Full report: schema, summary, prediction drift, performance, sequential |
| GET | `/api/v1/monitoring/runs/{id}/features[/{name}]` | Feature-level results / one feature with distributions |
| GET | `/api/v1/monitoring/runs/{id}/health` | Data drift, prediction drift, concept-drift evidence, performance |
| POST | `/api/v1/monitoring/runs/{id}/labels` | Evaluate ground-truth labels supplied later (stored separately) |
| GET | `/api/v1/monitoring/runs/compare?run_id=&run_id=` | Feature PSI/severity across runs |
| GET | `/api/v1/monitoring/overview` | Totals and latest state per model version |

Severity is assigned from PSI bands and gated by Benjamini-Hochberg-adjusted significance; the exact
rules are documented in `backend/app/services/monitoring/severity.py`, binning and test details in
`stats.py`, Page-Hinkley in `sequential.py`. Controlled drift experiments (synthetic data, fixed
seeds, real engine) run with `python -m experiments.drift_experiments` from `backend/` and as part of
`pytest`; they never touch the monitoring history.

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
pytest                      # integration tests use an isolated <POSTGRES_DB>_test database
                            # (created + migrated automatically); skipped if PostgreSQL is down

# frontend (from frontend/)
npm run typecheck
npm run lint
npm run build
```

## Data

Raw datasets are not committed (see `.gitignore`). Keep local datasets outside version control.
