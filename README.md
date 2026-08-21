# SmartHome Energy IQ

SmartHome Energy IQ is a production-oriented prototype and demo for household appliance energy forecasting, anomaly detection, and scenario-driven what-if planning. It combines research notebooks, an export pipeline for trained artifacts, and a lightweight FastAPI-backed dashboard intended for rapid deployment and MLOps integration.

**Architecture & Pipeline**

```mermaid
flowchart LR
  subgraph Development
    D1["Data and Notebooks\n(Models, Data_VIZ)"] --> D2["Training & Evaluation"]
    D2 --> D3["Export Artifacts\n(scripts/export_artifacts.py)"]
  end
  D3 --> Art["artifacts/\n(models & metadata)"]
  Art --> Runtime["Runtime\n(app: FastAPI + frontend)"]
  Runtime --> Users["Users / API clients"]
  Runtime --> Monitoring["Monitoring & Logs"]

  subgraph CI_CD
    CI["CI: tests, build, export"] --> Build["Build Image / Deploy"]
    CI --> D3
    Build --> Infra["Cloud Platform\n(Railway / Heroku / Docker Registry)"]
    Build --> Runtime
  end
```

**Components**

- **App:** FastAPI application and frontend: [app/main.py](app/main.py), [app/services.py](app/services.py), [app/schemas.py](app/schemas.py)
- **Artifacts:** exported models and metadata: [artifacts/random_forest_energy_model.joblib](artifacts/random_forest_energy_model.joblib), [artifacts/model_metadata.json](artifacts/model_metadata.json)
- **Notebooks & Models:** model development and analysis: [Models](Models) and [Data_VIZ](Data_VIZ)
- **Export Script:** artifact exporter: [scripts/export_artifacts.py](scripts/export_artifacts.py)
- **Deployment/config:** [requirements.txt](requirements.txt), [Procfile](Procfile), [nixpacks.toml](nixpacks.toml)
- **Tests:** basic service tests: [tests/test_service_startup.py](tests/test_service_startup.py)

**Tech Stack**

- **Programming languages:** Python 3.11+
- **Web framework:** FastAPI
- **ASGI server:** Uvicorn
- **Data & ML libraries:** pandas, numpy, scikit-learn, joblib
- **Deep learning / transformers (optional):** torch, transformers (used for optional TimesFM/benchmark models)
- **Validation / typing:** Pydantic
- **File upload multipart:** python-multipart
- **Testing:** pytest (project includes `tests/`)
- **Deployment & infra:** Docker (recommended), Railway, Heroku, Nixpacks
- **CI/CD:** GitHub Actions (recommended), any CI that can run Python workflows

The exact pinned Python packages for the repository are in `requirements.txt`.

**Live demo**

You can view the running demo here:

- Live app: https://smarthome-energy-iq-production.up.railway.app/

Scan the QR code to open the demo on a mobile device:

![QR code for live demo](https://api.qrserver.com/v1/create-qr-code/?size=200x200&data=https://smarthome-energy-iq-production.up.railway.app/)

**Key Features**

- Forecast household appliance energy over a short horizon using exported model artifacts.
- Anomaly detection endpoint for recent sensor batches.
- Simple what-if panel on the frontend for scenario simulations.
- MLOps-friendly artifact export and runtime fallback when artifacts are missing.

**Problem statement**

Residential energy use is often opaque to occupants and building managers: meter-level totals hide appliance-level behavior, anomalies that indicate faults or waste are difficult to detect in time, and non-expert users lack tools to test operational changes (for example, thermostat schedules) before applying them. This makes it hard to reduce waste, benchmark efficiency improvements, and inform decarbonization strategies at the household level.

**How this solution improves transparency**

- Appliance-level forecasting: provides short-horizon predictions for individual appliance groups, exposing which loads drive total consumption.
- Anomaly detection: surfaces unusual energy patterns that may indicate failing equipment, misconfiguration, or user behavior that increases energy use.
- What-if simulations: lets users test simple interventions (e.g., temperature adjustments) to estimate their effect before applying changes.
- Open artifacts & metadata: exported model artifacts and model metadata enable reproducibility and auditability of predictions.
- Accessible APIs and dashboard: makes insights shareable with occupants, facility managers, or researchers and supports downstream integration (energy analytics, demand response).
- MLOps practices: CI/CD and reproducible exports ensure model updates are tracked, giving stakeholders confidence in prediction quality over time.

These capabilities together make household energy use more transparent, actionable, and auditable for stakeholders (homeowners, building managers, researchers, and utilities).

**Local development (quick start)**

1. Create and activate a virtual environment (Windows example):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Start the application:

```bash
uvicorn app.main:app --reload
```

3. Open the dashboard in your browser at `http://127.0.0.1:8000` and exercise the API endpoints such as `POST /forecast` and `POST /anomaly`.

**Running tests**

```bash
pytest -q
```

**Deployment**

This project includes multiple deployment options. Pick the one that best fits your platform and scale needs.

- **GitHub Pages frontend + Railway backend (recommended split deployment):**
  - Static frontend source lives in [`docs/index.html`](docs/index.html) for GitHub Pages publishing.
  - Frontend API calls are configured to use the Railway backend at `https://smarthome-energy-iq-production.up.railway.app/`.
  - The `.nojekyll` file in `docs/` keeps asset handling simple for GitHub Pages.
  - In GitHub, go to **Settings → Pages**, then set:
    - **Source:** `Deploy from a branch`
    - **Branch:** `main`
    - **Folder:** `/docs`
  - Published frontend URL: `https://rjmolinag0213r.github.io/SmartHome-Energy-IQ/`
  - Ensure backend CORS allows the GitHub Pages origin above.

- **Railway / Heroku (simple):**
  - Ensure `requirements.txt` and `Procfile` are present (already included).
  - Push the repository to GitHub, connect the repo in Railway/Heroku, and let the platform detect the startup command.
  - Set environment variables as needed (examples below).

- **Docker (recommended for reproducible production):**
  - Add a `Dockerfile` (example outline below) and build/push an image to your registry.

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
```

- **Nixpacks / Render:** Use `nixpacks.toml` or platform auto-detection. Nixpacks will build a minimal container automatically from repo metadata.

Environment variables (examples):

- `ENABLE_TIMESFM` (boolean) — set to `true` to enable optional TimesFM checkpoints (requires `transformers` and `torch`).
- `ARTIFACTS_DIR` — defaults to `artifacts`; change only if you store models elsewhere.

**API summary**

- `GET /` — dashboard frontend
- `GET /health` — readiness/health check
- `GET /api/status` — model & runtime status
- `POST /forecast` — forecast endpoint (expects `history` array and `horizon_steps`)
- `POST /anomaly` — anomaly score for the latest reading

Refer to the original README's Forecast Input example or the request/response shapes in `app/schemas.py` for details.

**MLOps & Export pipeline**

- Model training and experimentation happen in `Models/` and `Data_VIZ/` notebooks.
- When a model is ready, run `scripts/export_artifacts.py` to serialize models and metadata into `artifacts/`.
- The FastAPI runtime loads artifacts from `artifacts/` at startup; if not present it falls back to heuristics or lightweight defaults for demo purposes.

**Team & Roles**

- **Ricardo Jose Molina Gonzalez**: MLOps Lead / Project owner — responsible for CI/CD, artifact export, runtime deployment, and MLOps pipelines.
- **Maanya Shukla**: Data Scientist — responsible for long short-term memory model development and experimental design.
- **Katherin Castillo-Reyes**: Data Scientist - responsible for model development and responsible for anomaly detection
- **Jadine Delfin-Watanabe**: Data Scientist - responsible for Data encoding and preprocessing pipeline

**Next steps & recommendations**

- Commit exported artifacts or use a model registry for production-grade deployments.
- Add CI that runs `scripts/export_artifacts.py`, builds a Docker image, and runs `pytest` on push.
- Pin large optional dependencies (`torch`, `transformers`) behind a feature flag to keep deployment lightweight by default.
