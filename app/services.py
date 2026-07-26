from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd

from .schemas import SmartHomeReading

FORECAST_FEATURE_COLUMNS = [
    "lights",
    "T1",
    "RH_1",
    "T2",
    "RH_2",
    "T3",
    "RH_3",
    "T4",
    "RH_4",
    "T5",
    "RH_5",
    "T6",
    "RH_6",
    "T7",
    "RH_7",
    "T8",
    "RH_8",
    "T9",
    "RH_9",
    "T_out",
    "Press_mm_hg",
    "RH_out",
    "Windspeed",
    "Visibility",
    "Tdewpoint",
    "hour",
    "day",
    "month",
    "dayofweek",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "avg_indoor_temp",
    "avg_indoor_humidity",
    "temp_difference",
    "temp_room_spread",
    "Appliances_lag_1",
    "Appliances_lag_2",
    "Appliances_lag_6",
    "Appliances_lag_12",
    "Appliances_rolling_3",
    "Appliances_rolling_6",
]

ANOMALY_FEATURE_COLUMNS = [
    "Appliances",
    "lights",
    "Appliances_change_1",
    "Appliances_deviation",
    "Appliances_rolling_std_6",
]

REQUIRED_COLUMNS = [
    "date",
    "Appliances",
    "lights",
    "T1",
    "RH_1",
    "T2",
    "RH_2",
    "T3",
    "RH_3",
    "T4",
    "RH_4",
    "T5",
    "RH_5",
    "T6",
    "RH_6",
    "T7",
    "RH_7",
    "T8",
    "RH_8",
    "T9",
    "RH_9",
    "T_out",
    "Press_mm_hg",
    "RH_out",
    "Windspeed",
    "Visibility",
    "Tdewpoint",
    "rv1",
    "rv2",
]


@dataclass(slots=True)
class LoadedArtifacts:
    forecast_model: object | None
    forecast_feature_columns: list[str]
    anomaly_model: object | None
    anomaly_feature_columns: list[str]
    forecast_backend_name: str
    anomaly_backend_name: str
    timesfm_enabled: bool
    timesfm_available: bool
    timesfm_message: str | None
    deployment_recommendation: str


class TimesFMBridge:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.available = False
        self.message: str | None = None
        self._module = None
        self._model = None

        self.model_id = os.getenv("TIMESFM_MODEL_ID", "google/timesfm-2.5-200m-transformers")

        if not enabled:
            self.message = "TimesFM disabled by configuration."
            return

        try:
            import torch
            from transformers.models.timesfm import TimesFmModelForPrediction
        except Exception as exc:  # pragma: no cover - optional dependency
            self.message = f"TimesFM dependencies are not available: {exc}"
            return

        self._module = torch

        try:
            self._model = TimesFmModelForPrediction.from_pretrained(self.model_id)
            self._model.eval()
        except Exception as exc:  # pragma: no cover - optional dependency
            self.message = f"TimesFM model could not be loaded: {exc}"
            return

        self.available = True
        self.message = f"TimesFM model loaded from {self.model_id}."

    def forecast(self, history: list[SmartHomeReading], horizon_steps: int) -> tuple[list[float], list[str]]:
        if not self.available:
            raise RuntimeError(self.message or "TimesFM is not available")

        frame = pd.DataFrame([reading.model_dump() for reading in history])
        series = self._module.tensor(frame["Appliances"].astype(float).to_numpy(), dtype=self._module.float32)

        with self._module.no_grad():
            outputs = self._model(past_values=[series], forecast_context_len=max(1024, len(series)))

        raw_predictions = getattr(outputs, "mean_predictions", None)
        if raw_predictions is None:
            raw_predictions = getattr(outputs, "full_predictions", None)
        if raw_predictions is None:
            raise RuntimeError("TimesFM returned no predictions.")

        if hasattr(raw_predictions, "detach"):
            raw_predictions = raw_predictions.detach().cpu().numpy()

        predictions = np.asarray(raw_predictions).reshape(-1).astype(float).tolist()
        notes: list[str] = []

        if not predictions:
            raise RuntimeError("TimesFM returned an empty prediction set.")

        if len(predictions) < horizon_steps:
            notes.append(
                f"TimesFM returned {len(predictions)} step(s); padded the remaining horizon with the last prediction."
            )
            predictions.extend([predictions[-1]] * (horizon_steps - len(predictions)))

        return predictions[:horizon_steps], notes


class SmartHomeModelService:
    def __init__(self, artifacts_dir: Path, enable_timesfm: bool) -> None:
        self.artifacts_dir = artifacts_dir
        self.timesfm = TimesFMBridge(enable_timesfm)
        self.artifacts = self._load_artifacts()

    def _load_joblib(self, *names: str) -> object | None:
        for name in names:
            candidate = self.artifacts_dir / name
            if candidate.exists():
                try:
                    return joblib.load(candidate)
                except Exception as exc:  # pragma: no cover - defensive runtime fallback
                    warnings.warn(f"Could not load model artifact {candidate.name}: {exc}")
        return None

    def _load_feature_columns(self, *names: str, default: list[str]) -> list[str]:
        for name in names:
            candidate = self.artifacts_dir / name
            if candidate.exists():
                if candidate.suffix == ".json":
                    import json

                    try:
                        return list(json.loads(candidate.read_text(encoding="utf-8")))
                    except Exception as exc:  # pragma: no cover - defensive fallback
                        warnings.warn(f"Could not load feature columns {candidate.name}: {exc}")
                        continue
                try:
                    loaded = joblib.load(candidate)
                    return list(loaded)
                except Exception as exc:  # pragma: no cover - defensive fallback
                    warnings.warn(f"Could not load feature columns {candidate.name}: {exc}")
        return default

    def _load_json(self, *names: str) -> dict[str, object]:
        for name in names:
            candidate = self.artifacts_dir / name
            if candidate.exists():
                import json

                return dict(json.loads(candidate.read_text(encoding="utf-8")))
        return {}

    def _load_artifacts(self) -> LoadedArtifacts:
        forecast_model = self._load_joblib(
            "random_forest_energy_model.joblib",
            "random_forest_energy_model.pkl",
            "lstm_energy_model.keras",
        )
        anomaly_model = self._load_joblib(
            "isolation_forest_anomaly.pkl",
            "anomaly_detection_model.pkl",
        )

        forecast_feature_columns = self._load_feature_columns(
            "feature_columns.json",
            "feature_columns.pkl",
            default=FORECAST_FEATURE_COLUMNS,
        )
        anomaly_feature_columns = self._load_feature_columns(
            "anomaly_feature_columns.json",
            "anomaly_feature_columns.pkl",
            default=ANOMALY_FEATURE_COLUMNS,
        )

        model_metadata = self._load_json("model_metadata.json")
        deployment_recommendation = str(
            model_metadata.get("best_overall_method")
            or model_metadata.get("recommended_forecast_backend")
            or ("Persistence Baseline" if forecast_model is not None else "Persistence Baseline")
        )

        if forecast_model is None:
            forecast_backend_name = "fallback_persistence"
        elif deployment_recommendation.lower().startswith("persistence"):
            forecast_backend_name = "persistence"
        else:
            forecast_backend_name = "notebook_artifact"

        return LoadedArtifacts(
            forecast_model=forecast_model,
            forecast_feature_columns=forecast_feature_columns,
            anomaly_model=anomaly_model,
            anomaly_feature_columns=anomaly_feature_columns,
            forecast_backend_name=forecast_backend_name,
            anomaly_backend_name="notebook_artifact" if anomaly_model is not None else "heuristic",
            timesfm_enabled=self.timesfm.enabled,
            timesfm_available=self.timesfm.available,
            timesfm_message=self.timesfm.message,
            deployment_recommendation=deployment_recommendation,
        )

    @staticmethod
    def _to_dataframe(history: Iterable[SmartHomeReading]) -> pd.DataFrame:
        rows = []
        for reading in history:
            rows.append(reading.model_dump())
        frame = pd.DataFrame(rows)
        if "date" not in frame.columns:
            frame["date"] = pd.Timestamp.utcnow().tz_localize(None)
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        if frame["date"].isna().any():
            raise ValueError("Each reading must include a valid date or timestamp.")
        frame = frame.sort_values("date").reset_index(drop=True)
        return frame

    @staticmethod
    def _engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
        engineered = frame.copy()

        engineered["hour"] = engineered["date"].dt.hour
        engineered["day"] = engineered["date"].dt.day
        engineered["month"] = engineered["date"].dt.month
        engineered["dayofweek"] = engineered["date"].dt.dayofweek
        engineered["is_weekend"] = (engineered["dayofweek"] >= 5).astype(int)
        engineered["hour_sin"] = np.sin(2 * np.pi * engineered["hour"] / 24)
        engineered["hour_cos"] = np.cos(2 * np.pi * engineered["hour"] / 24)
        engineered["avg_indoor_temp"] = engineered[[f"T{i}" for i in range(1, 10)]].mean(axis=1)
        engineered["avg_indoor_humidity"] = engineered[[f"RH_{i}" for i in range(1, 10)]].mean(axis=1)
        engineered["temp_difference"] = engineered["avg_indoor_temp"] - engineered["T_out"]
        engineered["temp_room_spread"] = engineered[[f"T{i}" for i in range(1, 10)]].max(axis=1) - engineered[
            [f"T{i}" for i in range(1, 10)]
        ].min(axis=1)

        engineered["Appliances_lag_1"] = engineered["Appliances"].shift(1)
        engineered["Appliances_lag_2"] = engineered["Appliances"].shift(2)
        engineered["Appliances_lag_6"] = engineered["Appliances"].shift(6)
        engineered["Appliances_lag_12"] = engineered["Appliances"].shift(12)
        engineered["Appliances_rolling_3"] = engineered["Appliances"].shift(1).rolling(window=3).mean()
        engineered["Appliances_rolling_6"] = engineered["Appliances"].shift(1).rolling(window=6).mean()

        engineered["Appliances_change_1"] = engineered["Appliances"] - engineered["Appliances"].shift(1)
        engineered["Appliances_deviation"] = engineered["Appliances"] - engineered["Appliances"].shift(1).rolling(window=6).mean()
        engineered["Appliances_rolling_std_6"] = engineered["Appliances"].shift(1).rolling(window=6).std()

        return engineered.dropna().reset_index(drop=True)

    @staticmethod
    def _engineer_anomaly_features(frame: pd.DataFrame) -> pd.DataFrame:
        engineered = frame.copy().sort_values("date").reset_index(drop=True)

        engineered["Appliances_lag_1"] = engineered["Appliances"].shift(1)
        engineered["Appliances_rolling_std_6"] = engineered["Appliances"].shift(1).rolling(window=6).std()
        engineered["Appliances_rolling_mean_6"] = engineered["Appliances"].shift(1).rolling(window=6).mean()
        engineered["Appliances_change_1"] = engineered["Appliances"] - engineered["Appliances_lag_1"]
        engineered["Appliances_deviation"] = engineered["Appliances"] - engineered["Appliances_rolling_mean_6"]

        return engineered.dropna().reset_index(drop=True)

    @staticmethod
    def _persistence_forecast(history: list[SmartHomeReading], horizon_steps: int) -> tuple[list[float], list[str]]:
        last_value = float(history[-1].Appliances)
        return [last_value for _ in range(horizon_steps)], ["Persistence baseline selected because it is the best measured forecast on this dataset."]

    def _model_forecast(self, frame: pd.DataFrame) -> float:
        if self.artifacts.forecast_model is None:
            return float(frame["Appliances"].iloc[-1])

        row = frame.iloc[-1]
        features = pd.DataFrame([{name: row[name] for name in self.artifacts.forecast_feature_columns}])
        prediction = self.artifacts.forecast_model.predict(features)
        return float(np.asarray(prediction).reshape(-1)[0])

    def forecast(self, history: list[SmartHomeReading], horizon_steps: int, prefer_timesfm: bool) -> tuple[str, list[float], list[str]]:
        notes: list[str] = []

        if prefer_timesfm and self.timesfm.available:
            try:
                values, timesfm_notes = self.timesfm.forecast(history=history, horizon_steps=horizon_steps)
                notes.extend(timesfm_notes)
                return "timesfm", [float(value) for value in values[:horizon_steps]], notes
            except Exception as exc:
                notes.append(f"TimesFM fallback used: {exc}")

        if self.artifacts.forecast_backend_name == "persistence":
            values, persistence_notes = self._persistence_forecast(history, horizon_steps)
            return "persistence", values, notes + persistence_notes

        frame = self._engineer_features(self._to_dataframe(history))
        next_value = self._model_forecast(frame)
        values = [next_value for _ in range(horizon_steps)]
        if self.artifacts.forecast_model is None:
            notes.append("No notebook export found; using persistence fallback.")
        return self.artifacts.forecast_backend_name, values, notes

    def anomaly_score(self, history: list[SmartHomeReading]) -> tuple[str, bool, float, list[str]]:
        frame = self._engineer_anomaly_features(self._to_dataframe(history))
        row = frame.iloc[-1]
        notes: list[str] = []

        if self.artifacts.anomaly_model is not None:
            features = pd.DataFrame([{name: row[name] for name in self.artifacts.anomaly_feature_columns}])
            score = float(np.asarray(self.artifacts.anomaly_model.decision_function(features)).reshape(-1)[0])
            label = int(np.asarray(self.artifacts.anomaly_model.predict(features)).reshape(-1)[0]) == -1
            return self.artifacts.anomaly_backend_name, label, score, notes

        rolling_std = float(row["Appliances_rolling_std_6"])
        if not np.isfinite(rolling_std) or rolling_std == 0:
            rolling_std = 1.0
        score = float(abs(row["Appliances_deviation"]) / rolling_std)
        is_anomaly = score > 3.0
        notes.append("No anomaly artifact found; using deviation-based heuristic.")
        return self.artifacts.anomaly_backend_name, is_anomaly, score, notes
