from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_URL = "https://archive.ics.uci.edu/static/public/374/data.csv"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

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


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    engineered = frame.copy().sort_values("date").reset_index(drop=True)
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


def main() -> None:
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_URL)
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d%H:%M:%S")
    df = df.sort_values("date").reset_index(drop=True)

    features = engineer_features(df)
    split_train = int(len(features) * 0.70)
    split_val = int(len(features) * 0.85)

    train = features.iloc[:split_train]
    val = features.iloc[split_train:split_val]
    test = features.iloc[split_val:]

    forecast_model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        max_depth=None,
        min_samples_leaf=2,
    )
    forecast_model.fit(pd.concat([train, val])[FORECAST_FEATURE_COLUMNS], pd.concat([train, val])["Appliances"])
    forecast_predictions = forecast_model.predict(test[FORECAST_FEATURE_COLUMNS])

    forecast_metrics = {
        "mae": float(mean_absolute_error(test["Appliances"], forecast_predictions)),
        "rmse": float(np.sqrt(mean_squared_error(test["Appliances"], forecast_predictions))),
        "r2": float(r2_score(test["Appliances"], forecast_predictions)),
    }

    persistence_predictions = test["Appliances_lag_1"]
    persistence_metrics = {
        "mae": float(mean_absolute_error(test["Appliances"], persistence_predictions)),
        "rmse": float(np.sqrt(mean_squared_error(test["Appliances"], persistence_predictions))),
        "r2": float(r2_score(test["Appliances"], persistence_predictions)),
    }

    recommended_forecast_backend = (
        "persistence"
        if persistence_metrics["rmse"] <= forecast_metrics["rmse"]
        else "notebook_artifact"
    )

    anomaly_model = IsolationForest(
        n_estimators=300,
        contamination=0.03,
        random_state=42,
    )
    anomaly_model.fit(features[ANOMALY_FEATURE_COLUMNS])

    joblib.dump(forecast_model, ARTIFACTS_DIR / "random_forest_energy_model.pkl")
    joblib.dump(anomaly_model, ARTIFACTS_DIR / "isolation_forest_anomaly.pkl")
    (ARTIFACTS_DIR / "feature_columns.json").write_text(
        pd.Series(FORECAST_FEATURE_COLUMNS).to_json(orient="values"),
        encoding="utf-8",
    )
    (ARTIFACTS_DIR / "anomaly_feature_columns.json").write_text(
        pd.Series(ANOMALY_FEATURE_COLUMNS).to_json(orient="values"),
        encoding="utf-8",
    )
    (ARTIFACTS_DIR / "model_metadata.json").write_text(
        pd.Series(
            {
                "forecast_model": "RandomForestRegressor",
                "anomaly_model": "IsolationForest",
                "train_rows": int(len(train)),
                "validation_rows": int(len(val)),
                "test_rows": int(len(test)),
                "forecast_metrics": forecast_metrics,
                "persistence_metrics": persistence_metrics,
                "recommended_forecast_backend": recommended_forecast_backend,
            }
        ).to_json(),
        encoding="utf-8",
    )

    print("Artifacts saved to:", ARTIFACTS_DIR)
    print("Forecast metrics:", forecast_metrics)
    print("Persistence metrics:", persistence_metrics)
    print("Recommended forecast backend:", recommended_forecast_backend)


if __name__ == "__main__":
    main()
