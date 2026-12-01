"""Pengujian unit dan smoke test UI Streamlit untuk BikunPredict."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from streamlit.testing.v1 import AppTest

from src.charts import create_daily_trend_chart
from src.config import BASE_DIR, JAM_OPS_LIST
from src.predictor import (
    classify_congestion,
    find_model_file,
    predict_passenger_count,
    recommend_alternative_hours,
    simulate_daily_trend,
)


class TestBikunPredictLogic(unittest.TestCase):
    """Uji logika klasifikasi, inferensi, simulasi, dan pembuatan grafik."""

    def test_classify_congestion_thresholds(self) -> None:
        self.assertEqual(classify_congestion(0)["label"], "Lengang")
        self.assertEqual(classify_congestion(19)["label"], "Lengang")
        self.assertEqual(classify_congestion(20)["label"], "Sedang")
        self.assertEqual(classify_congestion(35)["label"], "Sedang")
        self.assertEqual(classify_congestion(36)["label"], "Padat")

    def test_simulation_daily_trend_covers_operational_hours(self) -> None:
        trend_df, mode, warning = simulate_daily_trend(
            dari="Stasiun UI",
            ke="Fasilkom",
            hari="Senin",
            cuaca="Hujan",
            artifact=None,
        )
        self.assertEqual(mode, "simulasi")
        self.assertIsNone(warning)
        self.assertEqual(list(trend_df["jam"]), JAM_OPS_LIST)
        self.assertTrue((trend_df["banyak_penumpang"] >= 0).all())

        insights = recommend_alternative_hours(trend_df, selected_hour=8)
        self.assertIn("quietest", insights)
        self.assertIn("peak", insights)

        fig = create_daily_trend_chart(
            trend_df=trend_df,
            selected_hour=8,
            dari="Stasiun UI",
            ke="Fasilkom",
            hari="Senin",
            cuaca="Hujan",
        )
        self.assertGreaterEqual(len(fig.data), 2)

    def test_joblib_pipeline_integration(self) -> None:
        # Buat pipeline dummy kompatibel dengan skema kolom ["jam", "hari", "dari", "ke", "cuaca"]
        import pandas as pd

        sample_x = pd.DataFrame(
            [
                {"jam": 8, "hari": "Senin", "dari": "Stasiun UI", "ke": "Fasilkom", "cuaca": "Cerah"},
                {"jam": 14, "hari": "Senin", "dari": "Stasiun UI", "ke": "Fasilkom", "cuaca": "Hujan"},
                {"jam": 20, "hari": "Akhir Pekan", "dari": "Vokasi", "ke": "FIB", "cuaca": "Berawan"},
            ]
        )
        sample_y = np.array([32.0, 18.0, 7.0])

        pre = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["hari", "dari", "ke", "cuaca"]),
            ],
            remainder="passthrough",
        )
        pipe = Pipeline([("pre", pre), ("reg", LinearRegression())])
        pipe.fit(sample_x, sample_y)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / "bikun_model.joblib"
            joblib.dump(pipe, tmp_path)

            found = find_model_file(Path(tmpdir))
            self.assertEqual(found, tmp_path)

            loaded = joblib.load(found)
            pred, mode, warning = predict_passenger_count(
                dari="Stasiun UI",
                ke="Fasilkom",
                hari="Senin",
                jam=8,
                cuaca="Cerah",
                artifact=loaded,
            )
            self.assertEqual(mode, "model")
            self.assertIsNone(warning)
            self.assertGreaterEqual(pred, 0)


class TestStreamlitAppUI(unittest.TestCase):
    """Uji alur UI Streamlit (initial render, validasi dari == ke, dan submit prediksi)."""

    def test_app_flow_and_validation(self) -> None:
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=15)
        at.run()
        self.assertFalse(at.exception)

        # Pilih halte asal dan tujuan sama -> harus memunculkan error validasi
        at.selectbox[0].set_value("Fasilkom")
        at.selectbox[1].set_value("Fasilkom")
        at.button[0].click()
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 1)

        # Pilih halte berbeda -> harus berhasil memprediksi dan merender grafik
        at.selectbox[0].set_value("Stasiun UI")
        at.selectbox[1].set_value("Fasilkom")
        at.selectbox[2].set_value("Senin")
        at.slider[0].set_value(8)
        at.radio[0].set_value("Hujan")
        at.button[0].click()
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 0)


if __name__ == "__main__":
    unittest.main()
