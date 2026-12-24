from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
DOCS_DIR = PROJECT_ROOT / "docs"
LOGS_DIR = PROJECT_ROOT / "logs"
DB_PATH = PROJECT_ROOT / "data" / "quant.db"

RANDOM_STATE = 42
LABELS = [-1, 0, 1]
LABEL_NAMES = {-1: "利空", 0: "中性", 1: "利好"}
# Event strategy selected on the chronological development window only.
EVENT_SIGNAL_THRESHOLD = 0.15
EVENT_HOLD_DAYS = 3
EVENT_HALF_LIFE = 5.0
STRATEGY_DEVELOPMENT_RATIO = 0.70
LEGACY_SIGNAL_THRESHOLD = 0.10
SIGNAL_THRESHOLD = EVENT_SIGNAL_THRESHOLD
TRANSACTION_COST = 0.0005
RISK_FREE_RATE = 0.02
PRICE_START = "2025-01-01"
PRICE_END = "2026-11-14"

# Single-stock experiment mode. Change these values to track another A-share.
SINGLE_STOCK_MODE = True
TRACK_SYMBOL = "600519"
TRACK_NAME = "贵州茅台"
STOCK_PRICE_ADJUST = "qfq"
MIN_NEWS_ROWS = 1000
MAX_NEWS_DAILY_SHARE = 0.25



def ensure_dirs() -> None:
    for p in [DATA_RAW, DATA_PROCESSED, MODELS_DIR, ARTIFACTS_DIR, FIGURES_DIR, TABLES_DIR, DOCS_DIR, LOGS_DIR]:
        p.mkdir(parents=True, exist_ok=True)
