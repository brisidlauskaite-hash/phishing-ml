"""Bendri projekto nustatymai (R12: vienas seed, vienos vietos keliai)."""
from pathlib import Path

RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parent
DATA_RAW = BASE_DIR / "data" / "raw" / "Nazario_5.csv"
DATA_CLEAN = BASE_DIR / "data" / "processed" / "nazario5_clean.csv"
DATA_TRAIN = BASE_DIR / "data" / "processed" / "train.csv"
DATA_VAL = BASE_DIR / "data" / "processed" / "val.csv"
DATA_TEST = BASE_DIR / "data" / "processed" / "test.csv"
RESULTS_DIR = BASE_DIR / "results"

# Stulpeliai, iš kurių sudaromas laiško tekstas (pakeisk po inspect_data.py)
TEXT_COLUMNS = ["subject", "body"]
LABEL_COLUMN = "label"

# Etikečių žemėlapis: 1 = phishing, 0 = teisėtas laiškas
LABEL_MAP = {
    "1": 1, "phishing": 1, "phish": 1, "spam": 1,
    "0": 0, "ham": 0, "legitimate": 0, "safe": 0,
}

MIN_TEXT_CHARS = 20
# Per ilgi tekstai apkarpomi (None = neapkarpyti); sprendimas aprašomas ataskaitoje
MAX_TEXT_CHARS = 10_000

# Duomenų skirstymas (R2): 70 % mokymas, 15 % validavimas, 15 % testavimas
TEST_SIZE = 0.15
VAL_SIZE = 0.15
