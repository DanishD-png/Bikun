"""Konfigurasi konstanta dan parameter domain untuk BikunPredict."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
CSS_PATH = ASSETS_DIR / "style.css"

# Daftar halte Bis Kuning (Bikun) UI Depok dalam urutan putaran Lin Merah.
# Lin Biru memakai urutan yang sama tetapi berlawanan arah.
# Fasilkom tidak punya halte sendiri di model ini; area Fasilkom dilayani Halte FIK.
HALTE_LIST: list[str] = [
    "Asrama UI",
    "Menwa",
    "Stasiun UI",
    "FH",
    "Stasiun Pondok Cina",
    "Perpusat / Balairung",
    "RIK / FK",
    "FKM",
    "FIK",
    "FMIPA",
    "SOR / PNJ",
    "Pusgiwa",
    "Vokasi",
    "FT",
    "FEB",
    "FIB",
    "FISIP",
    "Psikologi",
]

# Warna/lin Bikun. Merah dan Biru melayani putaran yang berlawanan arah.
WARNA_BIKUN_LIST: list[str] = ["Merah", "Biru"]

HARI_LIST: list[str] = [
    "Senin",
    "Selasa",
    "Rabu",
    "Kamis",
    "Jumat",
    "Akhir Pekan",
]

CUACA_LIST: list[str] = [
    "Cerah",
    "Berawan",
    "Hujan",
]

# Jam operasional Bikun:
# - Senin-Jumat: 06.50-21.30 WIB, lalu Sapujagat 22.00-22.30 WIB.
# - Sabtu: 06.50-16.10 WIB.
# - Minggu dan hari libur nasional: tidak beroperasi.
# Pilihan waktu di UI memakai grid 30 menit, dengan tambahan titik buka/tutup.
JAM_MULAI: int = 7
JAM_SELESAI: int = 21
JAM_STEP_MENIT: int = 30
JAM_BUKA_MENIT: int = 6 * 60 + 50
JAM_TUTUP_MENIT: int = 21 * 60 + 30
JAM_OPS_MENIT: list[int] = (
    [JAM_BUKA_MENIT]
    + list(range(JAM_MULAI * 60, JAM_SELESAI * 60 + 1, JAM_STEP_MENIT))
    + [JAM_TUTUP_MENIT]
)
JAM_OPS_LABELS: list[str] = [f"{menit // 60:02d}:{menit % 60:02d}" for menit in JAM_OPS_MENIT]
JAM_OPS_LIST: list[float] = [menit / 60 for menit in JAM_OPS_MENIT]
JAM_OPERASIONAL_INFO: str = (
    "Senin-Jumat 06.50-21.30 WIB (Sapujagat 22.00-22.30) · "
    "Sabtu 06.50-16.10 WIB · Minggu/libur tutup"
)

# Ambang batas klasifikasi kepadatan penumpang (sesuai PRD v1.0)
AMBANG_LENGANG: int = 20   # < 20 penumpang
AMBANG_PADAT: int = 35     # > 35 penumpang

# Kapasitas maksimum bus untuk input "penumpang sebelum turun".
KAPASITAS_BUS: int = 60

# Nama file model prioritas di dalam folder models/
DEFAULT_MODEL_CANDIDATES: tuple[str, ...] = (
    "bikun_model.joblib",
    "model_bikun.joblib",
    "xgb_bikun.joblib",
    "model.joblib",
)
