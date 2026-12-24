from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    EVENT_HALF_LIFE,
    EVENT_HOLD_DAYS,
    EVENT_SIGNAL_THRESHOLD,
    LEGACY_SIGNAL_THRESHOLD,
    RISK_FREE_RATE,
    STRATEGY_DEVELOPMENT_RATIO,
    TRANSACTION_COST,
)


def aggregate_daily_sentiment(news: pd.DataFrame) -> pd.DataFrame:
    df = news.copy()
    df["date"] = pd.to_datetime(df["published_at"]).dt.normalize()
    daily = df.groupby("date").agg(
        news_count=("news_id", "count"),
        sentiment_score=("sentiment_score", "mean"),
        signal_sum=("trend_signal", "sum"),
        positive_count=("trend_signal", lambda x: int((x == 1).sum())),
        neutral_count=("trend_signal", lambda x: int((x == 0).sum())),
        negative_count=("trend_signal", lambda x: int((x == -1).sum())),
    ).reset_index()
    daily["signal"] = daily["sentiment_score"].clip(-1, 1)
    return daily.sort_values("date").reset_index(drop=True)


def build_event_signal(
    news: pd.DataFrame,
    prices: pd.DataFrame,
    half_life: float = EVENT_HALF_LIFE,
) -> pd.DataFrame:
    """Build a confidence-weighted, decayed signal available before each open.

    News is first aggregated by publication date. Missing calendar days enter the
    EWMA as zero (no news), and the resulting signal is shifted by one calendar
    day. Therefore a trading day t only uses news published on or before t-1.
    """
    if half_life <= 0:
        raise ValueError("half_life must be positive")
    px = prices.copy()
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px = px.sort_values("date").reset_index(drop=True)

    df = news.copy()
    df["date"] = pd.to_datetime(df["published_at"]).dt.normalize()
    weight = pd.to_numeric(df.get("confidence", 1.0), errors="coerce").fillna(0.25).clip(lower=0.05)
    df["_weight"] = weight
    df["_weighted_score"] = pd.to_numeric(df["sentiment_score"], errors="coerce").fillna(0.0) * weight
    daily = df.groupby("date").agg(
        weighted_score=("_weighted_score", "sum"),
        weight_sum=("_weight", "sum"),
        news_count=("news_id", "count"),
    ).reset_index()
    daily["event_sentiment"] = daily["weighted_score"] / daily["weight_sum"].replace(0, np.nan)
    daily["event_sentiment"] = daily["event_sentiment"].fillna(0.0).clip(-1, 1)

    start = min(px["date"].min(), daily["date"].min())
    end = max(px["date"].max(), daily["date"].max())
    calendar = pd.date_range(start, end, freq="D")
    event = daily.set_index("date")["event_sentiment"].reindex(calendar).fillna(0.0)
    decayed = event.ewm(halflife=half_life, adjust=False).mean()
    signal_prev_day = decayed.shift(1).fillna(0.0)

    out = pd.DataFrame({
        "date": calendar,
        "event_sentiment": event.values,
        "decayed_signal": decayed.values,
        "signal_t_minus_1": signal_prev_day.values,
    })
    counts = daily.set_index("date")["news_count"].reindex(calendar).fillna(0).astype(int)
    out["news_count"] = counts.values
    return out


def smooth_daily_signal(daily_signal: pd.DataFrame, alpha: float = 0.3, start=None, end=None) -> pd.DataFrame:
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    sig = daily_signal.copy()
    sig["date"] = pd.to_datetime(sig["date"]).dt.normalize()
    sig = sig.set_index("date")["signal"].sort_index()
    start = pd.Timestamp(start) if start is not None else sig.index.min()
    end = pd.Timestamp(end) if end is not None else sig.index.max()
    calendar = pd.date_range(start=start, end=end, freq="D")
    smoothed = sig.reindex(calendar).fillna(0.0).ewm(alpha=alpha, adjust=False).mean()
    return smoothed.rename("signal").reset_index().rename(columns={"index": "date"})


def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1
    return float(dd.min())


def _performance(returns: pd.Series, equity: pd.Series, position: pd.Series, turnover: pd.Series) -> dict:
    n = len(returns)
    total = float(equity.iloc[-1] - 1) if n else 0.0
    annual = float(equity.iloc[-1] ** (252 / n) - 1) if n and equity.iloc[-1] > 0 else -1.0
    vol = float(returns.std(ddof=0) * np.sqrt(252)) if n else 0.0
    excess = returns - RISK_FREE_RATE / 252
    sharpe = float(excess.mean() / returns.std(ddof=0) * np.sqrt(252)) if returns.std(ddof=0) > 0 else 0.0
    active = returns[position > 0]
    win_rate = float((active > 0).mean()) if len(active) else 0.0
    return {
        "total_return": total,
        "annual_return": annual,
        "annual_volatility": vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": _max_drawdown(equity),
        "trade_count": int((turnover > 0).sum()),
        "turnover": float(turnover.sum()),
        "exposure": float(position.mean()),
        "win_rate": win_rate,
        "trading_days": int(n),
    }


def _event_position(signal: pd.Series, theta: float, hold_days: int) -> pd.Series:
    if hold_days < 1:
        raise ValueError("hold_days must be at least 1")
    positions = []
    remaining = 0
    for value in signal.fillna(0.0):
        if value > theta:
            remaining = int(hold_days)
        positions.append(1.0 if remaining > 0 else 0.0)
        remaining = max(0, remaining - 1)
    return pd.Series(positions, index=signal.index, dtype=float)


def _trade_log(px: pd.DataFrame, position: pd.Series, signal: pd.Series, equity: pd.Series) -> pd.DataFrame:
    trades = []
    prev_pos = 0.0
    for idx, row in px.iterrows():
        if position.iloc[idx] != prev_pos:
            trades.append({
                "date": row["date"],
                "action": "买入" if position.iloc[idx] > prev_pos else "卖出",
                "price": float(row["open"]),
                "execution": "next_open",
                "signal_t_minus_1": float(signal.iloc[idx]),
                "equity_after": float(equity.iloc[idx]),
            })
            prev_pos = position.iloc[idx]
    return pd.DataFrame(trades)


def run_event_backtest(
    prices: pd.DataFrame,
    news: pd.DataFrame,
    theta: float = EVENT_SIGNAL_THRESHOLD,
    hold_days: int = EVENT_HOLD_DAYS,
    half_life: float = EVENT_HALF_LIFE,
    cost: float = TRANSACTION_COST,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    """Event-driven sentiment strategy with next-open execution.

    Positions are decided from news available through the previous calendar day
    and executed at the current day's open. The strategy earns only the
    open-to-close return on entry/exit days and close-to-open returns only for
    positions already held from the prior session.
    """
    px = prices.copy().sort_values("date").reset_index(drop=True)
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    signal_calendar = build_event_signal(news, px, half_life=half_life)
    signal_map = signal_calendar.set_index("date")["signal_t_minus_1"]
    px["signal_t_minus_1"] = px["date"].map(signal_map).fillna(0.0)
    px["event_sentiment"] = px["date"].map(signal_calendar.set_index("date")["event_sentiment"]).fillna(0.0)
    px["decayed_signal"] = px["date"].map(signal_calendar.set_index("date")["decayed_signal"]).fillna(0.0)

    px["position"] = _event_position(px["signal_t_minus_1"], theta, hold_days)
    previous_position = px["position"].shift(1).fillna(0.0)
    px["turnover"] = (px["position"] - previous_position).abs()
    px["overnight_return"] = (px["open"] / px["close"].shift(1) - 1).fillna(0.0)
    px["intraday_return"] = px["close"] / px["open"] - 1
    px["strategy_return"] = (
        previous_position * px["overnight_return"]
        + px["position"] * px["intraday_return"]
        - px["turnover"] * cost
    )

    benchmark_position = pd.Series(1.0, index=px.index)
    benchmark_previous = benchmark_position.shift(1).fillna(0.0)
    benchmark_turnover = (benchmark_position - benchmark_previous).abs()
    px["benchmark_return"] = (
        benchmark_previous * px["overnight_return"]
        + benchmark_position * px["intraday_return"]
        - benchmark_turnover * cost
    )
    px["strategy_equity"] = (1 + px["strategy_return"]).cumprod()
    px["benchmark_equity"] = (1 + px["benchmark_return"]).cumprod()
    px["strategy_drawdown"] = px["strategy_equity"] / px["strategy_equity"].cummax() - 1
    px["benchmark_drawdown"] = px["benchmark_equity"] / px["benchmark_equity"].cummax() - 1
    px["regime"] = np.where(px["position"] > 0, "持仓", "空仓")

    strategy = _performance(px["strategy_return"], px["strategy_equity"], px["position"], px["turnover"])
    benchmark = _performance(
        px["benchmark_return"],
        px["benchmark_equity"],
        pd.Series(1.0, index=px.index),
        benchmark_turnover,
    )
    metrics = {
        "strategy": strategy,
        "benchmark": benchmark,
        "excess_annual_return": strategy["annual_return"] - benchmark["annual_return"],
        "theta": theta,
        "hold_days": hold_days,
        "half_life": half_life,
        "transaction_cost": cost,
        "execution": "next_open",
        "signal_rule": "decayed sentiment St-1 > theta -> enter/refresh; hold N trading days",
    }
    trades = _trade_log(px, px["position"], px["signal_t_minus_1"], px["strategy_equity"])
    return px, trades, metrics, signal_calendar


def period_performance(
    equity: pd.DataFrame,
    split_ratio: float = STRATEGY_DEVELOPMENT_RATIO,
) -> pd.DataFrame:
    cut = max(1, min(len(equity) - 1, int(len(equity) * split_ratio)))
    periods = {
        "development": equity.iloc[:cut],
        "holdout": equity.iloc[cut:],
        "full": equity,
    }
    rows = []
    for period, frame in periods.items():
        for portfolio, prefix in [("strategy", "strategy"), ("benchmark", "benchmark")]:
            returns = frame[f"{prefix}_return"]
            eq = (1 + returns).cumprod()
            position = frame["position"] if portfolio == "strategy" else pd.Series(1.0, index=frame.index)
            turnover = frame["turnover"] if portfolio == "strategy" else (pd.Series(1.0, index=frame.index) - pd.Series(1.0, index=frame.index).shift(1).fillna(0.0)).abs()
            row = {"period": period, "portfolio": portfolio}
            row.update(_performance(returns, eq, position, turnover))
            rows.append(row)
    return pd.DataFrame(rows)


def select_event_strategy(
    prices: pd.DataFrame,
    news: pd.DataFrame,
    max_trades: int = 40,
    development_ratio: float = STRATEGY_DEVELOPMENT_RATIO,
) -> tuple[dict, pd.DataFrame]:
    """Select one event configuration using the development window only.

    To avoid rewarding high-turnover overfitting, the search first excludes
    configurations with more than ``max_trades`` full-sample trades, then picks
    the highest development-period total return. Holdout metrics are recorded
    for audit but are not used in ranking.
    """
    rows = []
    for half_life in (1.0, 2.0, 3.0, 5.0, 10.0, 20.0):
        for theta in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
            for hold_days in (1, 2, 3, 5):
                equity, _, metrics, _ = run_event_backtest(
                    prices,
                    news,
                    theta=theta,
                    hold_days=hold_days,
                    half_life=half_life,
                )
                periods = period_performance(equity, split_ratio=development_ratio).set_index(["period", "portfolio"])
                dev = periods.loc[("development", "strategy")]
                hold = periods.loc[("holdout", "strategy")]
                rows.append({
                    "half_life": half_life,
                    "threshold": theta,
                    "hold_days": hold_days,
                    "dev_total_return": dev["total_return"],
                    "dev_annual_return": dev["annual_return"],
                    "dev_sharpe": dev["sharpe_ratio"],
                    "dev_max_drawdown": dev["max_drawdown"],
                    "full_total_return": metrics["strategy"]["total_return"],
                    "full_sharpe": metrics["strategy"]["sharpe_ratio"],
                    "full_max_drawdown": metrics["strategy"]["max_drawdown"],
                    "trade_count": metrics["strategy"]["trade_count"],
                    "holdout_total_return": hold["total_return"],
                    "holdout_sharpe": hold["sharpe_ratio"],
                    "holdout_max_drawdown": hold["max_drawdown"],
                })
    table = pd.DataFrame(rows)
    eligible = table[table["trade_count"] <= max_trades].copy()
    if eligible.empty:
        eligible = table
    best_idx = eligible.sort_values(
        ["dev_total_return", "dev_sharpe"], ascending=[False, False]
    ).index[0]
    table["selected"] = table.index == best_idx
    row = table.loc[best_idx]
    best = {
        "half_life": float(row["half_life"]),
        "theta": float(row["threshold"]),
        "hold_days": int(row["hold_days"]),
        "max_trades": int(max_trades),
        "dev_total_return": float(row["dev_total_return"]),
        "dev_sharpe": float(row["dev_sharpe"]),
    }
    return best, table


def run_backtest(prices: pd.DataFrame, daily_signal: pd.DataFrame, theta: float = LEGACY_SIGNAL_THRESHOLD, cost: float = TRANSACTION_COST) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Legacy close-to-close state strategy retained for ablation comparisons."""
    px = prices.copy().sort_values("date").reset_index(drop=True)
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px["asset_return"] = px["close"].pct_change().fillna(0.0)

    sig = daily_signal.copy()
    sig["date"] = pd.to_datetime(sig["date"]).dt.normalize()
    sig = sig.set_index("date")["signal"]
    prev_calendar = px["date"] - pd.Timedelta(days=1)
    px["signal_t_minus_1"] = prev_calendar.map(sig).fillna(0.0)

    position = []
    current = 0.0
    for s in px["signal_t_minus_1"]:
        if s > theta:
            current = 1.0
        elif s < -theta:
            current = 0.0
        position.append(current)
    px["position"] = position
    px["turnover"] = px["position"].diff().abs().fillna(px["position"].abs())
    px["strategy_return"] = px["position"] * px["asset_return"] - px["turnover"] * cost
    px["benchmark_return"] = px["asset_return"] - px["turnover"].where(px.index == 0, 0) * cost
    px["strategy_equity"] = (1 + px["strategy_return"]).cumprod()
    px["benchmark_equity"] = (1 + px["benchmark_return"]).cumprod()
    px["strategy_drawdown"] = px["strategy_equity"] / px["strategy_equity"].cummax() - 1
    px["benchmark_drawdown"] = px["benchmark_equity"] / px["benchmark_equity"].cummax() - 1
    px["regime"] = np.select([px["position"] > 0], ["持仓"], default="空仓")

    strategy = _performance(px["strategy_return"], px["strategy_equity"], px["position"], px["turnover"])
    benchmark_turnover = pd.Series([1.0] + [0.0] * (len(px) - 1), index=px.index)
    benchmark = _performance(px["benchmark_return"], px["benchmark_equity"], pd.Series(1.0, index=px.index), benchmark_turnover)
    metrics = {
        "strategy": strategy,
        "benchmark": benchmark,
        "excess_annual_return": strategy["annual_return"] - benchmark["annual_return"],
        "theta": theta,
        "transaction_cost": cost,
        "signal_rule": "St-1 > theta -> long; St-1 < -theta -> cash; otherwise hold",
    }

    trades = []
    prev_pos = 0.0
    for _, row in px.iterrows():
        if row["position"] != prev_pos:
            trades.append({
                "date": row["date"], "action": "买入" if row["position"] > prev_pos else "卖出",
                "price": row["close"], "signal_t_minus_1": row["signal_t_minus_1"],
                "equity_after": row["strategy_equity"],
            })
            prev_pos = row["position"]
    trades_df = pd.DataFrame(trades)
    return px, trades_df, metrics


def threshold_sensitivity(prices: pd.DataFrame, daily_signal: pd.DataFrame, thresholds: list[float] | None = None, cost: float = TRANSACTION_COST) -> pd.DataFrame:
    thresholds = thresholds or [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
    rows = []
    for theta in thresholds:
        _, _, m = run_backtest(prices, daily_signal, theta=theta, cost=cost)
        s = m["strategy"]
        rows.append({
            "threshold": theta, "total_return": s["total_return"], "annual_return": s["annual_return"],
            "sharpe_ratio": s["sharpe_ratio"], "max_drawdown": s["max_drawdown"],
            "trade_count": s["trade_count"], "exposure": s["exposure"],
        })
    return pd.DataFrame(rows)


def event_threshold_sensitivity(
    prices: pd.DataFrame,
    news: pd.DataFrame,
    thresholds: list[float] | None = None,
    hold_days: int = EVENT_HOLD_DAYS,
    half_life: float = EVENT_HALF_LIFE,
    cost: float = TRANSACTION_COST,
) -> pd.DataFrame:
    thresholds = thresholds or [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    rows = []
    for theta in thresholds:
        _, _, m, _ = run_event_backtest(prices, news, theta=theta, hold_days=hold_days, half_life=half_life, cost=cost)
        s = m["strategy"]
        rows.append({
            "threshold": theta,
            "total_return": s["total_return"],
            "annual_return": s["annual_return"],
            "sharpe_ratio": s["sharpe_ratio"],
            "max_drawdown": s["max_drawdown"],
            "trade_count": s["trade_count"],
            "exposure": s["exposure"],
        })
    return pd.DataFrame(rows)
