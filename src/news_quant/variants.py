from __future__ import annotations

import pandas as pd

from .backtest import run_event_backtest
from .config import EVENT_HALF_LIFE, EVENT_HOLD_DAYS, EVENT_SIGNAL_THRESHOLD, TRANSACTION_COST


def run_variant_suite(news_scored: pd.DataFrame, prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Compare event-window variants under the same next-open execution.

    A is a weak-signal ablation, B introduces EWMA smoothing, and C is the
    selected strong-signal/short-decay event strategy.
    """
    configs = [
        {
            "variant": "A：弱信号+1日持有",
            "signal_method": "theta=0.10, half_life=1, hold=1",
            "theta": 0.10,
            "half_life": 1.0,
            "hold_days": 1,
        },
        {
            "variant": "B：EWMA平滑+1日持有",
            "signal_method": "theta=0.10, half_life=5, hold=1",
            "theta": 0.10,
            "half_life": 5.0,
            "hold_days": 1,
        },
        {
            "variant": "C：选中方案（EWMA+3日事件窗口）",
            "signal_method": f"theta={EVENT_SIGNAL_THRESHOLD:.2f}, half_life={EVENT_HALF_LIFE:g}, hold={EVENT_HOLD_DAYS}",
            "theta": EVENT_SIGNAL_THRESHOLD,
            "half_life": EVENT_HALF_LIFE,
            "hold_days": EVENT_HOLD_DAYS,
        },
    ]

    metrics_rows = []
    equity_parts = []
    summaries = {}
    benchmark_metrics = None

    for config in configs:
        equity, _, result, _ = run_event_backtest(
            prices,
            news_scored,
            theta=config["theta"],
            hold_days=config["hold_days"],
            half_life=config["half_life"],
            cost=TRANSACTION_COST,
        )
        if benchmark_metrics is None:
            benchmark_metrics = result["benchmark"]
            baseline = equity[["date", "benchmark_equity"]].copy()
            baseline["position"] = 1.0
            baseline["signal_t_minus_1"] = 0.0
            baseline["strategy_equity"] = baseline["benchmark_equity"]
            baseline["variant"] = "基线：Buy & Hold（次日开盘买入）"
            equity_parts.append(baseline)
            metrics_rows.append({
                "variant": "基线：Buy & Hold（次日开盘买入）",
                "signal_method": "none",
                **benchmark_metrics,
            })

        metrics_rows.append({
            "variant": config["variant"],
            "signal_method": config["signal_method"],
            **result["strategy"],
        })
        part = equity[["date", "position", "signal_t_minus_1", "strategy_equity", "benchmark_equity"]].copy()
        part["variant"] = config["variant"]
        equity_parts.append(part)
        summaries[config["variant"]] = result

    metrics = pd.DataFrame(metrics_rows)
    variant_equity = pd.concat(equity_parts, ignore_index=True)
    return metrics, variant_equity, summaries
