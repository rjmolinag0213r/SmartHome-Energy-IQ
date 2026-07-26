from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class SmartHomeReading(BaseModel):
    date: datetime | None = Field(default=None, description="Timestamp of the reading")
    Appliances: float = Field(..., ge=0, description="Target appliance energy in Wh")
    lights: float = Field(..., ge=0)
    T1: float
    RH_1: float
    T2: float
    RH_2: float
    T3: float
    RH_3: float
    T4: float
    RH_4: float
    T5: float
    RH_5: float
    T6: float
    RH_6: float
    T7: float
    RH_7: float
    T8: float
    RH_8: float
    T9: float
    RH_9: float
    T_out: float
    Press_mm_hg: float
    RH_out: float
    Windspeed: float
    Visibility: float
    Tdewpoint: float
    rv1: float = 0.0
    rv2: float = 0.0


class ForecastRequest(BaseModel):
    history: list[SmartHomeReading] = Field(..., min_length=13)
    horizon_steps: int = Field(default=1, ge=1, le=48)
    prefer_timesfm: bool = Field(default=False)


class ForecastPoint(BaseModel):
    step: int
    value_wh: float
    timestamp: datetime | None = None


class ForecastResponse(BaseModel):
    backend: str
    points: list[ForecastPoint]
    notes: list[str] = Field(default_factory=list)


class AnomalyRequest(BaseModel):
    history: list[SmartHomeReading] = Field(..., min_length=7)


class AnomalyResponse(BaseModel):
    backend: str
    is_anomaly: bool
    score: float
    notes: list[str] = Field(default_factory=list)


class StatusResponse(BaseModel):
    status: str
    artifacts_dir: str
    forecast_backend: str
    anomaly_backend: str
    timesfm_enabled: bool
    details: dict[str, Any]
