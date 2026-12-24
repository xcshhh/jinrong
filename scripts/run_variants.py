from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from news_quant.config import ARTIFACTS_DIR, DATA_PROCESSED, TABLES_DIR, ensure_dirs
from news_quant.plotting import variant_comparison
from news_quant.variants import run_variant_suite


def main() -> None:
    ensure_dirs()
    scored = pd.read_csv(DATA_PROCESSED / "news_scored.csv")
    prices = pd.read_csv(DATA_PROCESSED / "prices_clean.csv")
    metrics, equity, _ = run_variant_suite(scored, prices)
    metrics.to_csv(TABLES_DIR / "variant_metrics.csv", index=False, encoding="utf-8-sig")
    equity.to_csv(ARTIFACTS_DIR / "variant_equity.csv", index=False, encoding="utf-8-sig")
    with open(ARTIFACTS_DIR / "variant_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics.to_dict(orient="records"), f, ensure_ascii=False, indent=2)
    variant_comparison(equity, metrics)
    print(metrics[["variant", "total_return", "annual_return", "sharpe_ratio", "max_drawdown", "trade_count"]].to_string(index=False))


if __name__ == "__main__":
    main()
