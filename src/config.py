"""Konfigurasi konstanta dan parameter domain untuk BikunPredict."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
CSS_PATH = ASSETS_DIR / "style.css"

# Daftar halte Bis Kuning (Bikun) UI Depok
# Urutan dan nama dapat disesuaikan agar 100% sinkron dengan dataset Athalia & encoder Labib.
HALTE_LIST: list[str] = [
    "Stasiun UI",
    "Asrama UI",
    "Menwa",
    "Fasilkom",
    "Vokasi",
    "FISIP",
    "FIB",
    "FMIPA",
    "FT",
    "FEB",
    "FH",
    "Psikologi",
    "RIK / FK",
    "Perpusat / Balairung",
    "Gerbatama",
]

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

# Rentang jam operasional Bikun (07:00 - 21:00)
JAM_MULAI: int = 7
JAM_SELESAI: int = 21
JAM_OPS_LIST: list[int] = list(range(JAM_MULAI, JAM_SELESAI + 1))

# Ambang batas klasifikasi kepadatan penumpang (sesuai PRD v1.0)
AMBANG_LENGANG: int = 20   # < 20 penumpang
AMBANG_PADAT: int = 35     # > 35 penumpang

# Nama file model prioritas di dalam folder models/
DEFAULT_MODEL_CANDIDATES: tuple[str, ...] = (
    "bikun_model.joblib",
    "model_bikun.joblib",
    "xgb_bikun.joblib",
    "model.joblib",
)
