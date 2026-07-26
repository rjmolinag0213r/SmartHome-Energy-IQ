# SmartHome Energy IQ

SmartHome Energy IQ is a FastAPI prototype for household appliance energy forecasting, anomaly detection, and what-if planning.

## Project Overview

The project combines notebook research with a small web app:

- `Models/` contains the forecasting and anomaly notebooks.
- `Data_VIZ/` contains the exploratory notebooks and charts.
- `app/` serves the dashboard UI and API endpoints.
- `scripts/export_artifacts.py` exports notebook-trained artifacts for deployment.

## Main Features

- Forecast future appliance energy values from recent sensor readings.
- Check the latest reading for anomaly signals.
- Use a simple what-if scenario panel to estimate how temperature changes may affect energy use.
- View live model status and backend selection on the dashboard.

## Local Setup

1. Create and activate a virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Start the app with `uvicorn app.main:app --reload`.
4. Open `http://127.0.0.1:8000` in your browser.

## API Endpoints

- `GET /` - dashboard frontend.
- `GET /api/status` - model and deployment status.
- `GET /health` - simple health check.
- `POST /forecast` - appliance energy forecast.
- `POST /anomaly` - anomaly score for the latest reading.

## Forecast Input

The forecast endpoint expects a `history` array. For best results, send at least 13 readings so the lag and rolling features can be built.

Each reading should include:

- `date`
- `Appliances`
- `lights`
- `T1` through `T9`
- `RH_1` through `RH_9`
- `T_out`, `Press_mm_hg`, `RH_out`, `Windspeed`, `Visibility`, `Tdewpoint`
- `rv1`, `rv2`

Example request:

```json
{
  "history": [
    {
      "date": "2016-01-11T17:00:00",
      "Appliances": 60,
      "lights": 30,
      "T1": 19.89,
      "RH_1": 47.596667,
      "T2": 19.2,
      "RH_2": 44.79,
      "T3": 19.79,
      "RH_3": 44.73,
      "T4": 19.0,
      "RH_4": 45.29,
      "T5": 19.2,
      "RH_5": 44.72,
      "T6": 19.2,
      "RH_6": 44.81,
      "T7": 19.2,
      "RH_7": 44.64,
      "T8": 19.1,
      "RH_8": 44.61,
      "T9": 17.03,
      "RH_9": 45.53,
      "T_out": 6.6,
      "Press_mm_hg": 733.5,
      "RH_out": 92,
      "Windspeed": 7,
      "Visibility": 63,
      "Tdewpoint": 5.3,
      "rv1": 13.275433,
      "rv2": 13.275433
    }
  ],
  "horizon_steps": 3,
  "prefer_timesfm": false
}
```

## Railway Deployment

Railway can deploy this app directly because it already includes:

- a `requirements.txt`
- a `Procfile`
- a FastAPI app at `app.main:app`

### Railway steps

1. Push the repo to GitHub.
2. Create a new Railway project and connect the repo.
3. Let Railway detect the `Procfile` startup command.
4. Add environment variables if needed:
   - `ENABLE_TIMESFM=false` for the lightest startup path.
   - `ARTIFACTS_DIR=artifacts` only if you store model artifacts in that folder.
   - `TIMESFM_MODEL_ID` only if you want to override the default Hugging Face model.
5. Deploy and verify `GET /health` and `GET /api/status`.

### Recommended deployment note

The app is deployable on Railway in its current form. If the `artifacts/` folder is not present, the service still starts and falls back to the persistence or heuristic paths. For production-quality model-backed predictions, export and commit or upload the notebook artifacts into `artifacts/`.

## TimesFM

TimesFM is optional. The runtime can try the Hugging Face Transformers checkpoint `google/timesfm-2.5-200m-transformers`, but it is treated as a benchmark rather than the default production forecaster.

If you want to enable it, set `ENABLE_TIMESFM=true` and make sure the deployment can install `transformers` and `torch`.

## Bottom Line

This project is ready to deploy on Railway for a working prototype. The only thing to improve before a more polished production release is adding the exported notebook artifacts and, if needed, a smaller dependency set for faster builds.
