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
            ke="FIK",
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
            ke="FIK",
            hari="Senin",
            cuaca="Hujan",
        )
        self.assertGreaterEqual(len(fig.data), 2)

    def test_joblib_pipeline_integration(self) -> None:
        # Buat pipeline dummy kompatibel dengan skema fitur model BikunPredict.
        import pandas as pd

        sample_x = pd.DataFrame(
            [
                {
                    "jam": 8,
                    "hari": "Senin",
                    "dari": "Stasiun UI",
                    "ke": "FIK",
                    "cuaca": "Cerah",
                    "warna_bikun": "Merah",
                    "penumpang_sebelum_turun": 25,
                },
                {
                    "jam": 14,
                    "hari": "Senin",
                    "dari": "Stasiun UI",
                    "ke": "FIK",
                    "cuaca": "Hujan",
                    "warna_bikun": "Biru",
                    "penumpang_sebelum_turun": 40,
                },
                {
                    "jam": 20,
                    "hari": "Akhir Pekan",
                    "dari": "Vokasi",
                    "ke": "FIB",
                    "cuaca": "Berawan",
                    "warna_bikun": "Merah",
                    "penumpang_sebelum_turun": 25,
                },
            ]
        )
        sample_y = np.array([32.0, 18.0, 7.0])

        pre = ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore"),
                    ["hari", "dari", "ke", "cuaca", "warna_bikun"],
                ),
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
                ke="FIK",
                hari="Senin",
                jam=8,
                cuaca="Cerah",
                warna_bikun="Merah",
                penumpang_sebelum_turun=25,
                artifact=loaded,
            )
            self.assertEqual(mode, "model")
            self.assertIsNone(warning)
            self.assertGreaterEqual(pred, 0)


class TestStreamlitAppUI(unittest.TestCase):
    """Uji alur UI Streamlit: halte asal mengikuti halte sebelumnya dan prediksi berjalan."""

    def test_app_flow_and_ordered_stops(self) -> None:
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=15)
        at.run()
        self.assertFalse(at.exception)

        # Lin Merah: tujuan FMIPA -> asal otomatis FIK (Fasilkom dilayani Halte FIK)
        at.selectbox[0].set_value("Merah")
        at.selectbox[1].set_value("FMIPA")
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(at.selectbox[2].value, "FIK")

        # Lin Biru berjalan berlawanan arah: tujuan FMIPA -> asal SOR / PNJ
        at.selectbox[0].set_value("Biru")
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(at.selectbox[2].value, "SOR / PNJ")

        # Submit prediksi harus berhasil dan merender grafik
        at.selectbox[3].set_value("Senin")
        at.selectbox[4].set_value("08:00")
        at.radio[1].set_value("Hujan")
        at.button[0].click()
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 0)

        # Mode otomatis: slider penumpang hilang dan prediksi tetap bisa jalan
        at.radio[0].set_value("Prediksi otomatis")
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.slider), 0)
        at.button[0].click()
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 0)


if __name__ == "__main__":
    unittest.main()
