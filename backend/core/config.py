
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR.parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

API_HOST = "0.0.0.0"
API_PORT = 8000
DEFAULT_SEED = 42
