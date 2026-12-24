from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from news_quant.backtest import event_threshold_sensitivity, period_performance, run_event_backtest, select_event_strategy
from news_quant.config import (
    ARTIFACTS_DIR,
    DATA_PROCESSED,
    DATA_RAW,
    EVENT_HALF_LIFE,
    EVENT_HOLD_DAYS,
    EVENT_SIGNAL_THRESHOLD,
    MIN_NEWS_ROWS,
    SINGLE_STOCK_MODE,
    STRATEGY_DEVELOPMENT_RATIO,
    TABLES_DIR,
    TRACK_NAME,
    TRACK_SYMBOL,
    ensure_dirs,
)
from news_quant.data import clean_news, clean_prices, save_datasets, validate_news_quality, write_database
from news_quant.logging_utils import get_logger
from news_quant.modeling import train_and_compare
from news_quant.plotting import backtest_charts, data_overview, model_results, sentiment_timeline, variant_comparison
from news_quant.sentiment import score_dataframe
from news_quant.variants import run_variant_suite

log = get_logger("pipeline")


def _float(x) -> float:
    return round(float(x), 6)


def main() -> None:
    ensure_dirs()
    raw_news = pd.read_csv(DATA_RAW / "news_raw.csv")
    raw_prices = pd.read_csv(DATA_RAW / "prices_raw.csv")
    news, clean_stats = clean_news(raw_news)
    prices = clean_prices(raw_prices)
    if SINGLE_STOCK_MODE:
        news = news[news["symbol"].astype(str) == TRACK_SYMBOL].copy()
    quality = validate_news_quality(news)
    clean_stats.update({f"quality_{k}": v for k, v in quality.items()})
    log.info("Cleaned data: %s news rows, %s price rows, quality=%s", len(news), len(prices), quality)

    scored = score_dataframe(news)
    save_datasets(news, prices, clean_stats)
    scored.to_csv(DATA_PROCESSED / "news_scored.csv", index=False, encoding="utf-8-sig")
    log.info("Sentiment label distribution: %s", scored["trend_signal"].value_counts().to_dict())

    best_model, model_metrics, class_metrics, cm, predictions, tuning = train_and_compare(scored)
    model_metrics.to_csv(TABLES_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")
    tuning.to_csv(TABLES_DIR / "model_tuning.csv", index=False, encoding="utf-8-sig")
    class_metrics.to_csv(TABLES_DIR / "class_metrics.csv", index=False, encoding="utf-8-sig")
    cm.to_csv(TABLES_DIR / "confusion_matrix.csv", encoding="utf-8-sig")
    predictions.to_csv(ARTIFACTS_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig")
    log.info("Best model: %s", model_metrics.iloc[0].to_dict())

    selected, strategy_search = select_event_strategy(prices, scored, max_trades=40)
    strategy_search.to_csv(TABLES_DIR / "strategy_search.csv", index=False, encoding="utf-8-sig")
    log.info("Selected strategy from development window: %s", selected)
    equity, trades, bt_metrics, event_signal = run_event_backtest(
        prices,
        scored,
        theta=selected["theta"],
        hold_days=selected["hold_days"],
        half_life=selected["half_life"],
    )
    sensitivity = event_threshold_sensitivity(
        prices,
        scored,
        thresholds=[0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35],
        hold_days=selected["hold_days"],
        half_life=selected["half_life"],
    )
    periods = period_performance(equity)
    equity.to_csv(ARTIFACTS_DIR / "backtest_equity.csv", index=False, encoding="utf-8-sig")
    trades.to_csv(ARTIFACTS_DIR / "trades.csv", index=False, encoding="utf-8-sig")
    event_signal.to_csv(ARTIFACTS_DIR / "daily_signal.csv", index=False, encoding="utf-8-sig")
    sensitivity.to_csv(TABLES_DIR / "threshold_sensitivity.csv", index=False, encoding="utf-8-sig")
    periods.to_csv(TABLES_DIR / "backtest_periods.csv", index=False, encoding="utf-8-sig")

    variant_metrics, variant_equity, variant_summary = run_variant_suite(scored, prices)
    variant_metrics.to_csv(TABLES_DIR / "variant_metrics.csv", index=False, encoding="utf-8-sig")
    variant_equity.to_csv(ARTIFACTS_DIR / "variant_equity.csv", index=False, encoding="utf-8-sig")
    with open(ARTIFACTS_DIR / "variant_summary.json", "w", encoding="utf-8") as f:
        json.dump(variant_metrics.to_dict(orient="records"), f, ensure_ascii=False, indent=2)
    log.info("Variant comparison: %s", variant_metrics[["variant", "total_return", "annual_return", "sharpe_ratio", "trade_count"]].to_dict(orient="records"))

    metrics_rows = []
    for portfolio in ["strategy", "benchmark"]:
        row = {"portfolio": portfolio}
        row.update(bt_metrics[portfolio])
        metrics_rows.append(row)
    backtest_table = pd.DataFrame(metrics_rows)
    backtest_table.to_csv(TABLES_DIR / "backtest_metrics.csv", index=False, encoding="utf-8-sig")
    with open(ARTIFACTS_DIR / "backtest_summary.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in bt_metrics.items()}, f, ensure_ascii=False, indent=2, default=str)

    write_database(scored, event_signal, equity, model_metrics)

    data_overview(scored, prices)
    sentiment_timeline(scored)
    model_results(model_metrics, cm)
    backtest_charts(equity, sensitivity)
    variant_comparison(variant_equity, variant_metrics)

    counts = scored["sentiment_label"].value_counts()
    dominant = counts.idxmax() if len(counts) else "未知"
    best = model_metrics.iloc[0].to_dict()
    strategy = bt_metrics["strategy"]
    benchmark = bt_metrics["benchmark"]
    period_lookup = periods.set_index(["period", "portfolio"]).to_dict(orient="index")
    summary = {
        "project_title": f"基于新闻情感信号的{TRACK_NAME}量化回测与系统实现" if SINGLE_STOCK_MODE else "基于新闻情感信号的量化回测与系统实现",
        "track_symbol": TRACK_SYMBOL if SINGLE_STOCK_MODE else "sh000300",
        "track_name": TRACK_NAME if SINGLE_STOCK_MODE else "沪深300",
        "data": {
            "news_rows_raw": clean_stats["raw_rows"],
            "news_rows_clean": int(len(scored)),
            "removed_rows": clean_stats["removed_rows"],
            "price_rows": int(len(prices)),
            "news_start": str(pd.to_datetime(scored["published_at"]).min()),
            "news_end": str(pd.to_datetime(scored["published_at"]).max()),
            "price_start": str(pd.to_datetime(prices["date"]).min().date()),
            "price_end": str(pd.to_datetime(prices["date"]).max().date()),
            "duplicate_removed": clean_stats.get("removed_title_time_duplicates", 0) + clean_stats.get("removed_url_duplicates", 0) + clean_stats.get("removed_content_duplicates", 0),
            "news_days": quality["news_days"],
            "max_daily_share": quality["max_daily_share"],
            "source_counts": pd.read_csv(DATA_RAW / "news_raw.csv")["origin"].value_counts().to_dict(),
        },
        "sentiment": {
            "positive": int((scored["trend_signal"] == 1).sum()),
            "neutral": int((scored["trend_signal"] == 0).sum()),
            "negative": int((scored["trend_signal"] == -1).sum()),
            "dominant": dominant,
            "mean_score": _float(scored["sentiment_score"].mean()),
        },
        "model": {
            "best_model": best["model"],
            "macro_f1": _float(best["macro_f1"]),
            "accuracy": _float(best["accuracy"]),
            "weighted_f1": _float(best["weighted_f1"]),
            "cv_macro_f1": None if pd.isna(best.get("cv_macro_f1")) else _float(best["cv_macro_f1"]),
            "train_rows": int(best["train_rows"]),
            "test_rows": int(best["test_rows"]),
        },
        "strategy": {
            "name": "EWMA事件窗口策略",
            "threshold": selected["theta"],
            "half_life": selected["half_life"],
            "hold_days": selected["hold_days"],
            "execution": "next_open",
            "development_ratio": STRATEGY_DEVELOPMENT_RATIO,
            "selection_rule": "development return max, trade_count <= 40",
        },
        "backtest": {
            "threshold": selected["theta"],
            "strategy_total_return": _float(strategy["total_return"]),
            "strategy_annual_return": _float(strategy["annual_return"]),
            "strategy_sharpe": _float(strategy["sharpe_ratio"]),
            "strategy_max_drawdown": _float(strategy["max_drawdown"]),
            "strategy_trade_count": int(strategy["trade_count"]),
            "strategy_exposure": _float(strategy["exposure"]),
            "benchmark_total_return": _float(benchmark["total_return"]),
            "benchmark_annual_return": _float(benchmark["annual_return"]),
            "benchmark_sharpe": _float(benchmark["sharpe_ratio"]),
            "benchmark_max_drawdown": _float(benchmark["max_drawdown"]),
            "excess_annual_return": _float(bt_metrics["excess_annual_return"]),
            "periods": {f"{k[0]}_{k[1]}": {m: _float(v) for m, v in row.items()} for k, row in period_lookup.items()},
        },
    }
    with open(ARTIFACTS_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log.info("Pipeline complete. Summary: %s", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
