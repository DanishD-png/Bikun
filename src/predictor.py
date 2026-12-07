"""Logika pemuatan model ML (.joblib), inferensi, klasifikasi kepadatan, dan simulasi harian."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    AMBANG_LENGANG,
    AMBANG_PADAT,
    DEFAULT_MODEL_CANDIDATES,
    HALTE_LIST,
    JAM_OPS_LIST,
    MODELS_DIR,
)


def find_model_file(models_dir: Path = MODELS_DIR) -> Path | None:
    """Cari file model .joblib di direktori models/."""
    if not models_dir.exists():
        return None

    for candidate in DEFAULT_MODEL_CANDIDATES:
        candidate_path = models_dir / candidate
        if candidate_path.is_file():
            return candidate_path

    joblib_files = sorted(models_dir.glob("*.joblib"))
    return joblib_files[0] if joblib_files else None


@st.cache_resource(show_spinner=False)
def load_model_artifact(model_path_str: str) -> Any:
    """Muat artefak model .joblib sekali saja menggunakan cache Streamlit."""
    return joblib.load(Path(model_path_str))


def classify_congestion(passenger_count: int) -> dict[str, str]:
    """Klasifikasikan estimasi jumlah penumpang ke status Lengang, Sedang, atau Padat."""
    if passenger_count < AMBANG_LENGANG:
        return {
            "label": "Lengang",
            "level": "lengang",
            "emoji": "🟢",
            "color": "#16A34A",
            "bg_color": "#DCFCE7",
            "border_color": "#86EFAC",
            "description": "Banyak kursi tersedia. Waktu ideal untuk langsung berangkat ke halte.",
        }
    if passenger_count <= AMBANG_PADAT:
        return {
            "label": "Sedang",
            "level": "sedang",
            "emoji": "🟡",
            "color": "#D97706",
            "bg_color": "#FEF3C7",
            "border_color": "#FCD34D",
            "description": "Cukup ramai, kemungkinan masih bisa naik tanpa menunggu terlalu lama.",
        }
    return {
        "label": "Padat",
        "level": "padat",
        "emoji": "🔴",
        "color": "#DC2626",
        "bg_color": "#FEE2E2",
        "border_color": "#FCA5A5",
        "description": "Antrean berpotensi penuh. Pertimbangkan jam alternatif di grafik tren harian.",
    }


def _format_hour_label(hour: float) -> str:
    """Ubah angka jam desimal (mis. 8.5) menjadi label HH:MM."""
    total_menit = int(round(float(hour) * 60))
    return f"{total_menit // 60:02d}:{total_menit % 60:02d}"


def _build_input_dataframe(
    dari: str,
    ke: str,
    hari: str,
    jam: float,
    cuaca: str,
    warna_bikun: str = "Merah",
    penumpang_sebelum_turun: int = 25,
) -> pd.DataFrame:
    """Bentuk DataFrame satu baris sesuai kontrak kolom dataset sintetik."""
    return pd.DataFrame(
        [
            {
                "jam": jam,
                "hari": hari,
                "dari": dari,
                "ke": ke,
                "cuaca": cuaca,
                "warna_bikun": warna_bikun,
                "penumpang_sebelum_turun": penumpang_sebelum_turun,
            }
        ]
    )


def _predict_with_artifact(
    artifact: Any,
    input_df: pd.DataFrame,
    pakai_penumpang: bool = True,
) -> float:
    """Jalankan inferensi terhadap berbagai format artefak .joblib yang umum."""
    # Format 1: Dictionary bundle, mis. {"model": ..., "encoder": ...} atau {"pipeline": ...}
    if isinstance(artifact, dict):
        if not pakai_penumpang and "pipeline_tanpa_penumpang" in artifact:
            pipeline_tanpa = artifact["pipeline_tanpa_penumpang"]
            kolom_tanpa = artifact.get("columns_tanpa_penumpang")
            fitur_df = input_df.copy()
            if kolom_tanpa is not None:
                fitur_df = fitur_df[[col for col in kolom_tanpa if col in fitur_df.columns]]
            return float(pipeline_tanpa.predict(fitur_df)[0])

        if "pipeline" in artifact:
            return float(artifact["pipeline"].predict(input_df)[0])

        model = artifact.get("model")
        if model is None:
            raise ValueError("Artefak dictionary .joblib tidak memiliki key 'model' atau 'pipeline'.")

        encoder = artifact.get("encoder")
        encoders = artifact.get("encoders")
        columns = artifact.get("columns") or artifact.get("features")

        features_df = input_df.copy()
        if columns is not None:
            features_df = features_df[[col for col in columns if col in features_df.columns]]

        if encoders and isinstance(encoders, dict):
            for col, col_encoder in encoders.items():
                if col in features_df.columns:
                    features_df[col] = col_encoder.transform(features_df[col])
            return float(model.predict(features_df)[0])

        if encoder is not None:
            transformed = encoder.transform(features_df)
            return float(model.predict(transformed)[0])

        return float(model.predict(features_df)[0])

    # Format 2: Langsung sklearn Pipeline / XGBRegressor / estimator
    if hasattr(artifact, "predict"):
        return float(artifact.predict(input_df)[0])

    raise TypeError(f"Format artefak .joblib tidak dikenali: {type(artifact).__name__}")


def _simulate_heuristic_passengers(
    dari: str,
    ke: str,
    hari: str,
    jam: float,
    cuaca: str,
    warna_bikun: str = "Merah",
    penumpang_sebelum_turun: int | None = None,
) -> int:
    """Hitung estimasi demo deterministik saat file .joblib belum tersedia."""
    # Pola jam sibuk kampus UI: pagi (07:30-09:30), siang (11:30-13:30), sore (16:00-18:00)
    morning_peak = 26 * math.exp(-((jam - 8.2) ** 2) / 2.2)
    midday_peak = 18 * math.exp(-((jam - 12.3) ** 2) / 2.8)
    evening_peak = 28 * math.exp(-((jam - 16.8) ** 2) / 2.5)
    base = 7.0 + morning_peak + midday_peak + evening_peak

    # Pengaruh hari
    if hari == "Akhir Pekan":
        base *= 0.42
    elif hari == "Jumat":
        base *= 0.92

    # Pengaruh cuaca (hujan cenderung meningkatkan pengguna Bikun)
    weather_factor = {"Cerah": 1.0, "Berawan": 1.07, "Hujan": 1.24}.get(cuaca, 1.0)
    base *= weather_factor

    # Lin Biru sedikit lebih sepi daripada lin Merah pada jam yang sama.
    base *= 0.96 if warna_bikun == "Biru" else 1.0

    # Pengaruh halte sibuk (Stasiun UI, Fasilkom, Vokasi, FISIP, FIB, FMIPA, FT)
    busy_stops = {"Stasiun UI", "Vokasi", "Fasilkom", "FT", "FISIP", "FMIPA", "FIB"}
    route_bonus = 0.0
    if dari in busy_stops:
        route_bonus += 4.0
    if ke in busy_stops:
        route_bonus += 2.5

    # Variasi jarak antar halte agar tiap pasangan rute terasa realistis
    try:
        idx_diff = abs(HALTE_LIST.index(dari) - HALTE_LIST.index(ke))
    except ValueError:
        idx_diff = 3
    distance_factor = 1.0 + min(idx_diff, 8) * 0.02

    estimate = round((base + route_bonus) * distance_factor)
    if penumpang_sebelum_turun is not None:
        estimate = min(estimate, max(0, int(penumpang_sebelum_turun)))
    return max(0, min(estimate, 60))


def predict_passenger_count(
    dari: str,
    ke: str,
    hari: str,
    jam: float,
    cuaca: str,
    warna_bikun: str = "Merah",
    penumpang_sebelum_turun: int = 25,
    pakai_penumpang: bool = True,
    artifact: Any = None,
) -> tuple[int, str, str | None]:
    """
    Prediksi jumlah penumpang untuk satu titik waktu.

    Mengembalikan tuple (jumlah_penumpang, mode, pesan_fallback):
    - mode == "model" jika menggunakan artefak .joblib
    - mode == "simulasi" jika file .joblib belum ada atau gagal diprediksi
    """
    if artifact is not None:
        try:
            input_df = _build_input_dataframe(
                dari=dari,
                ke=ke,
                hari=hari,
                jam=jam,
                cuaca=cuaca,
                warna_bikun=warna_bikun,
                penumpang_sebelum_turun=penumpang_sebelum_turun,
            )
            raw_pred = _predict_with_artifact(
                artifact,
                input_df,
                pakai_penumpang=pakai_penumpang,
            )
            clamped = max(0, int(round(raw_pred)))
            return clamped, "model", None
        except Exception as exc:  # noqa: BLE001 - fallback aman agar UI tetap informatif
            fallback_val = _simulate_heuristic_passengers(
                dari=dari,
                ke=ke,
                hari=hari,
                jam=jam,
                cuaca=cuaca,
                warna_bikun=warna_bikun,
                penumpang_sebelum_turun=penumpang_sebelum_turun if pakai_penumpang else None,
            )
            return fallback_val, "simulasi", f"Model .joblib gagal memproses input ({exc}); beralih ke mode simulasi."

    simulated_val = _simulate_heuristic_passengers(
        dari=dari,
        ke=ke,
        hari=hari,
        jam=jam,
        cuaca=cuaca,
        warna_bikun=warna_bikun,
        penumpang_sebelum_turun=penumpang_sebelum_turun if pakai_penumpang else None,
    )
    return simulated_val, "simulasi", None


def simulate_daily_trend(
    dari: str,
    ke: str,
    hari: str,
    cuaca: str,
    warna_bikun: str = "Merah",
    penumpang_sebelum_turun: int = 25,
    pakai_penumpang: bool = True,
    artifact: Any = None,
) -> tuple[pd.DataFrame, str, str | None]:
    """Simulasikan prediksi kepadatan di seluruh jam operasional (07:00 - 21:00)."""
    rows: list[dict[str, Any]] = []
    active_mode = "simulasi"
    warning_msg: str | None = None

    for hour in JAM_OPS_LIST:
        count, mode, err_msg = predict_passenger_count(
            dari=dari,
            ke=ke,
            hari=hari,
            jam=hour,
            cuaca=cuaca,
            warna_bikun=warna_bikun,
            penumpang_sebelum_turun=penumpang_sebelum_turun,
            pakai_penumpang=pakai_penumpang,
            artifact=artifact,
        )
        if mode == "model":
            active_mode = "model"
        if err_msg and warning_msg is None:
            warning_msg = err_msg

        status_info = classify_congestion(count)
        rows.append(
            {
                "jam": hour,
                "jam_label": _format_hour_label(hour),
                "banyak_penumpang": count,
                "status": status_info["label"],
                "warna": status_info["color"],
            }
        )

    return pd.DataFrame(rows), active_mode, warning_msg


def recommend_alternative_hours(trend_df: pd.DataFrame, selected_hour: int) -> dict[str, Any]:
    """Cari rekomendasi jam paling lengang dan alternatif terdekat yang lebih sepi."""
    if trend_df.empty:
        return {}

    selected_row = trend_df.loc[trend_df["jam"] == selected_hour].iloc[0]
    selected_count = int(selected_row["banyak_penumpang"])

    work_df = trend_df.assign(jarak_jam=(trend_df["jam"] - selected_hour).abs())

    # Jam paling lengang sepanjang hari (jika seri, pilih yang paling dekat dengan jam dipilih)
    sorted_best = work_df.sort_values(by=["banyak_penumpang", "jarak_jam", "jam"])
    quietest_row = sorted_best.iloc[0]

    # Alternatif terdekat dalam jendela +/- 2 jam yang lebih lengang dari jam pilihan
    nearby_quieter = work_df[
        (work_df["jam"] != selected_hour)
        & (work_df["jarak_jam"] <= 2)
        & (work_df["banyak_penumpang"] < selected_count)
    ].sort_values(by=["banyak_penumpang", "jarak_jam", "jam"])

    nearby_option = None
    if not nearby_quieter.empty:
        row = nearby_quieter.iloc[0]
        nearby_option = {
            "jam": float(row["jam"]),
            "jam_label": str(row["jam_label"]),
            "banyak_penumpang": int(row["banyak_penumpang"]),
            "status": str(row["status"]),
            "selisih": selected_count - int(row["banyak_penumpang"]),
        }

    # Jam puncak (peak hour)
    peak_row = trend_df.sort_values(by=["banyak_penumpang", "jam"], ascending=[False, True]).iloc[0]

    return {
        "quietest": {
            "jam": float(quietest_row["jam"]),
            "jam_label": str(quietest_row["jam_label"]),
            "banyak_penumpang": int(quietest_row["banyak_penumpang"]),
            "status": str(quietest_row["status"]),
        },
        "nearby_quieter": nearby_option,
        "peak": {
            "jam": float(peak_row["jam"]),
            "jam_label": str(peak_row["jam_label"]),
            "banyak_penumpang": int(peak_row["banyak_penumpang"]),
            "status": str(peak_row["status"]),
        },
        "avg_passengers": int(round(float(np.mean(trend_df["banyak_penumpang"])))),
    }
