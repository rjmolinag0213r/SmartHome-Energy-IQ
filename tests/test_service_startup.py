import json
import tempfile
import unittest
from pathlib import Path

from app.services import SmartHomeModelService


class ServiceStartupTests(unittest.TestCase):
    def test_startup_falls_back_when_artifact_is_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            artifacts_dir = Path(tmpdir)
            (artifacts_dir / "random_forest_energy_model.joblib").write_text("not-a-valid-artifact", encoding="utf-8")
            (artifacts_dir / "feature_columns.json").write_text(json.dumps(["lights", "T1"]), encoding="utf-8")
            (artifacts_dir / "anomaly_feature_columns.json").write_text(json.dumps(["Appliances", "lights"]), encoding="utf-8")

            service = SmartHomeModelService(artifacts_dir, enable_timesfm=False)

            self.assertIsNone(service.artifacts.forecast_model)
            self.assertIsNone(service.artifacts.anomaly_model)
            self.assertEqual(service.artifacts.forecast_backend_name, "fallback_persistence")
            self.assertEqual(service.artifacts.anomaly_backend_name, "heuristic")
            self.assertEqual(service.artifacts.forecast_feature_columns, ["lights", "T1"])


if __name__ == "__main__":
    unittest.main()
