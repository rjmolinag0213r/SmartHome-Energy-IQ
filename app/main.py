from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from .schemas import (
    AnomalyRequest,
    AnomalyResponse,
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    StatusResponse,
)
from .services import SmartHomeModelService

APP_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", APP_ROOT / "artifacts"))
ENABLE_TIMESFM = os.getenv("ENABLE_TIMESFM", "false").strip().lower() in {"1", "true", "yes", "on"}

service = SmartHomeModelService(ARTIFACTS_DIR, ENABLE_TIMESFM)
INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"

app = FastAPI(
    title="SmartHome Energy IQ API",
    version="0.1.0",
    description="Forecast appliance energy and flag anomalies using notebook-derived models.",
)


@app.get("/", response_class=HTMLResponse)
def root() -> HTMLResponse:
    if INDEX_HTML.exists():
        return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))

    return HTMLResponse("<h1>SmartHome Energy IQ</h1><p>Frontend is not available.</p>", status_code=200)


@app.get("/api/status", response_model=StatusResponse)
def status() -> StatusResponse:
    return StatusResponse(
        status="ok",
        artifacts_dir=str(ARTIFACTS_DIR),
        forecast_backend=service.artifacts.forecast_backend_name,
        anomaly_backend=service.artifacts.anomaly_backend_name,
        timesfm_enabled=service.artifacts.timesfm_enabled,
        details={
            "recommended_forecast_backend": service.artifacts.deployment_recommendation,
            "timesfm_available": service.artifacts.timesfm_available,
            "timesfm_message": service.artifacts.timesfm_message,
            "forecast_feature_count": len(service.artifacts.forecast_feature_columns),
            "anomaly_feature_count": len(service.artifacts.anomaly_feature_columns),
            "notes": [
                "Use /docs for interactive API testing.",
                "Export notebook artifacts into the artifacts/ directory for full model-backed inference.",
            ],
        },
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy"}


@app.post("/forecast", response_model=ForecastResponse)
def forecast(request: ForecastRequest) -> ForecastResponse:
    try:
        backend, values, notes = service.forecast(
            history=request.history,
            horizon_steps=request.horizon_steps,
            prefer_timesfm=request.prefer_timesfm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    latest_date = request.history[-1].date
    points: list[ForecastPoint] = []
    for step, value in enumerate(values, start=1):
        timestamp = None
        if latest_date is not None:
            timestamp = latest_date + step * __import__("datetime").timedelta(minutes=10)
        points.append(ForecastPoint(step=step, value_wh=float(value), timestamp=timestamp))

    return ForecastResponse(backend=backend, points=points, notes=notes)


@app.post("/anomaly", response_model=AnomalyResponse)
def anomaly(request: AnomalyRequest) -> AnomalyResponse:
    try:
        backend, is_anomaly, score, notes = service.anomaly_score(request.history)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return AnomalyResponse(backend=backend, is_anomaly=is_anomaly, score=score, notes=notes)
