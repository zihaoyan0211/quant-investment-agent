# Agentic Quantitative Investment & Trading Platform

**An end-to-end quantitative research platform combining point-in-time financial data, leakage-aware machine learning, event-driven backtesting, portfolio risk management, and human-governed AI agents.**

Research workflows are exposed through an authenticated FastAPI service, a Streamlit dashboard, and 12 read-only Model Context Protocol (MCP) tools. Durable background jobs, artifact provenance, testing, and observability connect the research pipeline to the application layer.

**Research and simulation only. No live trading, brokerage connectivity, or real-money order execution.**

[Architecture](#architecture) · [Research workflow](#research-workflow) · [Quickstart](#quickstart) · [MCP integration](#mcp-integration) · [Deployment](#deployment-and-observability) · [Testing](#testing-and-validation)

| Project status | Technology | Development environment |
|---|---|---|
| Integrated research platform (v0.12.0) | Python, LangGraph, FastAPI, PyTorch, PostgreSQL, Redis, MCP | macOS Apple Silicon (M3 Pro), Python 3.11; Linux CPU deployment configuration |

## What the platform does

A researcher can submit an experiment through the dashboard, review a locked research plan, obtain independent approval, and retrieve a verified report containing out-of-sample backtests, portfolio risk, model provenance and financial evidence. The same authorized research results are available to external AI agents through MCP.

The system is designed to make research **reproducible, auditable and resistant to look-ahead bias**, rather than to claim profitable investment performance.

- **Research intelligence:** point-in-time market data, technical and cross-sectional factors, financial news and sentiment, company fundamentals, and versioned machine-learning experiments.
- **Strategy and portfolio evaluation:** leak-aware nested walk-forward validation, event-driven simulation, risk-constrained allocation, cost sensitivity, stress tests and benchmark comparisons.
- **Governed AI access:** LangGraph orchestration, evidence-based reports, persistent checkpoints, independent approval, authenticated dashboard/API access and read-only MCP tools.
- **Reliable execution:** durable jobs, idempotency, worker leases and retries, integrity checks, monitoring, backups and a containerized deployment configuration.

## Architecture

```mermaid
flowchart TB
    UI["Streamlit research dashboard"]
    HOST["MCP host / LangGraph client"]
    MCP["Read-only MCP server"]
    API["FastAPI · JWT / RBAC"]
    HTTP["Research submissions · HTTP 202"]
    JOBS[("SQLite durable jobs / sessions")]
    REDIS[("Redis wake queue")]
    WORKER["Background worker"]
    GRAPH["LangGraph research workflow"]
    HUMAN["Independent human approval"]
    DATA[("PostgreSQL market data / feature snapshots")]
    NLP[("Point-in-time news / fundamental observations")]
    OVERLAY["Separate NLP feature overlay / IC"]
    ML["Feature engineering / ML / OOS registry"]
    BT["Event-driven simulation"]
    RISK["Portfolio optimization / risk"]
    EXP["Nested research / robustness evaluation"]
    ART["Verified reports / audit / artifacts"]
    MON["Prometheus / Grafana"]

    UI --> API
    HOST <-->|stdio| MCP
    MCP -->|Read-only authenticated requests| API
    API --> HTTP --> JOBS
    HTTP --> REDIS
    JOBS --> WORKER
    REDIS -->|Wake notification| WORKER
    WORKER --> GRAPH
    GRAPH <-->|Locked plan and approval| HUMAN
    DATA --> ML --> BT --> RISK --> EXP
    GRAPH --> EXP
    EXP --> ART
    NLP -->|Strict observation cutoff| API
    NLP --> OVERLAY
    DATA -->|Frozen decision times| OVERLAY
    ART --> API
    API --> MON
    JOBS --> MON
```

**Design boundaries.** PostgreSQL stores market data and feature runs; SQLite stores the local research control plane, checkpoints, and the separately versioned financial corpus. Redis accelerates worker discovery but is not the authoritative job store. MCP reads the same authenticated API as the dashboard, rather than accessing trusted model binaries or databases directly.

## Research workflow

A research session brings market data, predictive modeling, simulated execution and evidence into a common workflow.

1. **Establish the research scope.** Ingest and validate OHLCV and exchange calendars, construct point-in-time snapshots, compute rolling indicators and cross-sectional factors, and keep future-return labels separate. News and annual financial observations retain publication/observation timestamps, revision history and source references.
2. **Train and validate predictive models.** Use regression or classification with linear/logistic models and random forests, or install optional XGBoost, LightGBM and neural MLP/LSTM estimators. Training-only preprocessing, feature selection, purged walk-forward splits, nested hyperparameter search and versioned model manifests preserve out-of-sample lineage. Optional SHAP explanations and MLflow tracking support further analysis.
3. **Simulate and evaluate a strategy.** An event-driven engine translates signals into simulated positions and fills, accounting for transaction costs, slippage, corporate actions and the cash/position ledger. Portfolio constraints, mean-variance, minimum variance, risk parity and Black-Litterman allocation support risk-aware research. Reports compare strategy and buy-and-hold benchmark folds and measure NAV, drawdown, turnover, Sharpe, Sortino, Calmar, VaR and CVaR. Grid, random and Optuna searches, bootstrap, Monte Carlo, cost sensitivity and regime/stress diagnostics test robustness.
4. **Attach financial evidence and generate a report.** Search time-eligible news using TF-IDF, compute sentiment and comparable annual financial ratios, and export a separate research feature overlay with IC/Rank IC diagnostics. The LangGraph workflow verifies scope and artifact identities, records evidence and publishes a report with traceable research provenance.
5. **Access results and monitor execution.** The authenticated dashboard exposes research status, approvals, NAV, risk, model manifests, experiments and report exports. A read-only MCP service exposes the same authorized evidence to compatible AI hosts. Durable jobs and worker heartbeats keep long-running work separate from API requests, while Prometheus/Grafana and audit records help operators inspect failures and latency.

### Key engineering guarantees

| Design concern | Implementation |
| --- | --- |
| Historical information availability | Enforce observation-time cutoffs and distinguish strict point-in-time data from retrospective data. A newly downloaded historical record is not automatically treated as known in the past. |
| Evaluation integrity | Separate feature and label availability, train preprocessing on eligible training samples, and select hyperparameters in inner folds rather than the held-out outer folds. |
| Traceability | Bind research reports to FeatureRun and model identities; track experiment configuration, evidence IDs and content hashes. |
| Simulation integrity | Enforce next-session simulated fills, explicit ledger accounting, and consistent benchmark dates; do not present independent fold accounts as a continuous live portfolio. |
| Human control and security | Require an independent approval for compute, constrain tool arguments, verify short-lived JWTs and scope access by role and session. MCP has no approval, compute, write or real-order tools. |
| Fault recovery | Persist session and job state atomically, deduplicate requests, renew worker leases, retry safe preflight failures and flag uncertain effects rather than blindly repeating them. |

## Tech stack

| Layer | Technologies |
| --- | --- |
| Financial data | pandas, NumPy, exchange-calendars, yfinance, SEC EDGAR |
| Persistence | PostgreSQL, SQLAlchemy, Alembic, SQLite WAL, Redis |
| Modeling | scikit-learn, optional XGBoost, LightGBM, PyTorch, SHAP, MLflow |
| Quantitative research | SciPy, Optuna, historical simulation, walk-forward validation |
| Agent and NLP | LangGraph, optional Google GenAI intent classification, TF-IDF, optional local FinBERT, official MCP Python SDK |
| API and UI | FastAPI, Pydantic, Streamlit, JWT, Argon2 |
| Operations | Docker Compose, Prometheus, Grafana, GitHub Actions, unittest |

## Repository structure

```text
quant-investment-ai/
├── quant_ai/
│   ├── market_data/       # Providers, PostgreSQL repositories, calendar/cache
│   ├── features/          # PIT snapshots, factors, labels and IC evaluation
│   ├── ml/                # Training, OOS predictions and model registry
│   ├── backtest/          # Strategies, execution engine and portfolio ledger
│   ├── portfolio/         # Optimization, constraints and risk analytics
│   ├── research/          # Nested validation and experiment tracking
│   ├── agent/             # LangGraph plans, evidence, approval and audit
│   ├── dashboard/         # JWT API, persistent sessions and Streamlit
│   ├── production/        # Durable jobs, worker, evaluation and recovery
│   ├── financial/         # News, fundamentals, NLP and feature overlay
│   └── financial_mcp/     # MCP server, gateway, host and graph integration
├── migrations/            # Alembic schema revisions
├── deploy/                # Catalog, secrets, observability and operator scripts
├── data/                  # Synthetic price fixtures
├── tests/                 # Unit, API, integration, UI and deployment tests
├── .github/workflows/     # CI configuration
├── compose.yaml           # Local PostgreSQL / Redis development services
├── compose.production.yaml
├── Dockerfile
└── pyproject.toml
```

Source entry points: [research engine](quant_ai/research/), [agent](quant_ai/agent/), [production API and worker](quant_ai/production/), [financial NLP](quant_ai/financial/), [MCP integration](quant_ai/financial_mcp/).

## Quickstart

### Prerequisites

- Python 3.11 recommended. The full research/agent stack has been exercised on an Apple Silicon M3 Pro.
- A virtual environment or Conda environment.
- Docker Compose for the local Redis service or full deployment. The offline research demo does not require a database, broker or LLM API key.

After cloning the repository, run the commands from its root.

```bash
python -m venv .venv
source .venv/bin/activate

python -m pip install -e '.[market,features,ml,backtest,portfolio,research,research-optuna,agent,dashboard,production,financial,financial-mcp]'
```

Use a Python 3.11 interpreter to create the virtual environment. Optional GPU/model extras can be installed separately; no CUDA is required.

### 1. Run an offline quantitative research experiment

This is the shortest route to the core research engine. It creates a fresh run directory and uses deterministic synthetic data.

```bash
mkdir -p artifacts
RUN_DIR="$(mktemp -d "$PWD/artifacts/quickstart.XXXXXX")"

python -m quant_ai.research demo \
  --search random --trials 1 --simulations 100 \
  --registry "$RUN_DIR/registry" \
  --tracking-db "$RUN_DIR/experiments.db" \
  --output "$RUN_DIR/research.json"

echo "Research report: $RUN_DIR/research.json"
```

The experiment produces versioned model artifacts, strategy and buy-and-hold benchmark folds, simulated portfolio diagnostics and a persistent experiment record. Independent fold accounts are not a continuous live portfolio.

### 2. Launch the authenticated research workspace

Start Redis using the development Compose file, then initialize a **new** synthetic workspace. The default local Redis port is 56379.

```bash
docker compose up -d redis

export QUANT_DASHBOARD_ROOT="$PWD/artifacts/github_demo"
export QUANT_CATALOG="$PWD/deploy/catalog.json"
export QUANT_QUEUE_URL="redis://127.0.0.1:56379/1"
export QUANT_QUEUE_NAMESPACE="quant:research:github-demo"
export QUANT_JWT_SECRET="$(python -c 'import secrets;print(secrets.token_hex(32))')"

python -m quant_ai.dashboard create-user researcher --role researcher
python -m quant_ai.dashboard create-user approver --role approver
python -m quant_ai.financial demo

python -m uvicorn quant_ai.production.api:create_app --factory \
  --host 127.0.0.1 --port 8190 --workers 1
```

Choose distinct passwords when prompted. User creation is required only the first time. Keep the signing secret fixed for the running session; never commit it. The synthetic catalog requires no PostgreSQL data or external credentials.

In a second terminal, activate the same Python environment, enter the repository root and set the same workspace and queue variables:

```bash
export QUANT_DASHBOARD_ROOT="$PWD/artifacts/github_demo"
export QUANT_QUEUE_URL="redis://127.0.0.1:56379/1"
export QUANT_QUEUE_NAMESPACE="quant:research:github-demo"

python -m quant_ai.production.worker
```

In a third terminal, activate the same environment and start the UI:

```bash
export QUANT_RESEARCH_API="http://127.0.0.1:8190"

streamlit run quant_ai/dashboard/ui.py \
  --server.address 127.0.0.1 --server.port 8510
```

| Interface | Local URL |
| --- | --- |
| Research dashboard | http://127.0.0.1:8510 |
| Interactive API documentation | http://127.0.0.1:8190/docs |
| Liveness / readiness | http://127.0.0.1:8190/health · http://127.0.0.1:8190/ready |
| API metrics | http://127.0.0.1:8190/metrics |

**Research walkthrough:**

1. Sign in as `researcher`, create a session in **compute** mode using the synthetic source, and set trials to 1.
2. The API returns an accepted job; the worker produces a locked research plan. Refresh until the session is pending approval.
3. Sign in as the separate `approver`, inspect and approve the plan. Refresh until the research completes.
4. Inspect NAV, risk, benchmark performance, model manifests, experiment evidence, simulated fills and the downloadable report.
5. Open **Financial news & fundamentals**, select the synthetic corpus, use symbol `DEMO0`, cutoff `2024-02-01T00:00:00Z` and a query such as `revenue profit`.

### 3. Verify a completed report

Use the research session ID (not a FeatureRun, job or model ID) with the workspace configured above:

```bash
python -m quant_ai.production evaluate YOUR_COMPLETED_SESSION_ID
```

Evaluation checks evidence and artifact integrity, simulated fill ordering, NAV and drawdown consistency, aligned benchmarks, historical risk recomputation and fold-reset aggregation. Passing these checks is evidence of structural consistency, not investment performance or future predictability.

## MCP integration

The [MCP server](quant_ai/financial_mcp/server.py) uses the official MCP Python SDK (v1) and the stdio transport. All exposed tools access the existing JWT-authenticated API over loopback. The server exposes no write, compute, approval or order tools.

| Category | Tools |
| --- | --- |
| Research access | `list_sources`, `list_sessions`, `job_status` |
| Quantitative research | `market_data`, `factor_research`, `model_registry`, `backtest_summary`, `portfolio_risk`, `research_experiment`, `paper_events` |
| Financial NLP | `news_search`, `fundamental_research` |

With the API running, acquire a short-lived actor token using the existing researcher account:

```bash
python deploy/scripts/mcp_login.py \
  --username researcher --output .secrets/m12/session.jwt

export QUANT_RESEARCH_API="http://127.0.0.1:8190"
export QUANT_MCP_TOKEN_FILE="$PWD/.secrets/m12/session.jwt"
export QUANT_MCP_AUDIT_DIR="$PWD/artifacts/github_demo/mcp-audit"

python -m quant_ai.financial_mcp.client --list-only

python -m quant_ai.financial_mcp.client --graph \
  --symbol DEMO0 --as-of 2024-02-01T00:00:00Z \
  --query "revenue profit" --synthetic
```

The host starts a real MCP subprocess, discovers tools, verifies content-addressed results and produces a bounded LangGraph research summary. The local host [configuration example](deploy/mcp-client.example.json) supports other compatible stdio hosts. Use a new token-file path when renewing an expired token; do not publish signing secrets or access tokens.

## Deployment and observability

A separate [Compose configuration](compose.production.yaml) defines an isolated, production-oriented local stack: API, worker, Streamlit, PostgreSQL, Redis, Alembic migration, Prometheus and Grafana.

Stop the native API/dashboard first if their host ports are occupied.

```bash
python deploy/scripts/init_secrets.py
docker compose -f compose.production.yaml config --quiet
docker compose -f compose.production.yaml up -d --build
docker compose -f compose.production.yaml ps
```

Dashboard: port 8510; API: 8190; Prometheus: 9190; Grafana: 3100. PostgreSQL and Redis remain on the internal network. The stack uses separate persistent volumes and secret files rather than embedding credentials in images. User accounts and the synthetic financial corpus must be initialized inside the container state root before use.

Metrics include HTTP request rate and histogram-based P50/P95/P99 latency, durable job states, worker heartbeat age, live workers and retry attempts. Operator utilities support quiesced SQLite state snapshots with SHA-256 manifests and PostgreSQL backup/restore into a fresh database. See [deployment scripts](deploy/scripts/).

This is a local/single-host deployment configuration, not a claim of a fully hardened, highly available or externally deployed financial production service.

## Testing and validation

Run the self-contained operational, financial-data and MCP test suites without loading previously generated research artifacts:

```bash
python -m unittest discover -s tests -p 'test_module1[012]*.py' -v
```

Tests requiring existing strict PostgreSQL data or Redis have explicit opt-in flags; leave them disabled on a clean checkout. MCP protocol integration requires the `financial-mcp` dependency extra.

**Recorded local validation: 37 scoped tests passed on December 29, 2026.** These runs covered authenticated API and UI behavior, persistent checkpoints, durable job recovery, Redis and strict PostgreSQL integration, financial data leakage prevention, report integrity, backup recovery and actual MCP stdio communication. They are scoped development results, not a claim that every historical test or container deployment has passed.

The end-to-end scenario starts a real SDK stdio subprocess and Uvicorn HTTP server, processes a research plan through the worker and independent approval, and retrieves verified quantitative and financial evidence. The offline quickstart was also exercised and produced a research report with two outer folds.

CI definitions: [operational and deployment checks](.github/workflows/module10.yml) and [financial NLP and MCP integration checks](.github/workflows/module11-12.yml). These workflows are provided for reproducible CI; local results are not a GitHub Actions badge or a performance benchmark.

## Limitations

- Historical/synthetic results do not establish alpha, causality or future returns. Backtest execution is deliberately simplified; no real-time paper broker or live-order endpoint is implemented.
- Strict backtests require genuine historical observations. Recent vendor downloads cannot be treated as evidence of what was known at a past decision time.
- Financial news ingestion accepts operator-curated licensed archives. No paid live-news subscription is bundled. The SEC adapter has been tested against fixtures; live SEC requests are not validated here.
- Default NLP research uses a deterministic English sentiment baseline. FinBERT is an optional local model adapter with MPS/CPU fallback; real FinBERT weights have not been exercised in the recorded tests. No automatic model download is required for the default demo.
- NLP features are exported as a separate point-in-time overlay, not silently incorporated into the existing ML models or OOS reports.
- The native environment supports optional Apple Silicon MPS execution; the supplied Docker image uses CPU. Actual container deployment and remote CI execution should be verified on the target host.
- Stateful components are designed for single-host operation. Redis is advisory and the durable store prevents automatic replay of uncertain external effects; this is not an exactly-once distributed transaction guarantee.
- Generated models, research state, secrets, datasets with restricted licenses and backup files are not intended for public repository publication. Only load trusted local model artifacts.

## Research-only notice

This project is an engineering and quantitative-research portfolio. It does not provide investment recommendations, execute real trades or make claims of profitable performance.
