from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from news_quant.backtest import build_event_signal, run_backtest, run_event_backtest, smooth_daily_signal
from news_quant.data import clean_prices, validate_news_quality
from news_quant.sentiment import score_text


class SentimentTest(unittest.TestCase):
    def test_positive_text(self):
        out = score_text("公司业绩超预期，净利润同比增长并宣布回购", "订单增长，需求旺盛。")
        self.assertEqual(out["trend_signal"], 1)
        self.assertGreater(out["sentiment_score"], 0.16)

    def test_negative_text(self):
        out = score_text("公司业绩不及预期并下调指引", "监管处罚与亏损风险上升。")
        self.assertEqual(out["trend_signal"], -1)
        self.assertLess(out["sentiment_score"], -0.16)


class DataTest(unittest.TestCase):
    def test_price_cleaner_accepts_chinese_date_column(self):
        raw = pd.DataFrame({"日期": ["2026-01-02", "2026-01-05"], "收盘": [100.0, 101.0]})
        out = clean_prices(raw)
        self.assertEqual(len(out), 2)
        self.assertEqual(str(out.loc[0, "date"].date()), "2026-01-02")

    def test_quality_check_rejects_single_day_news(self):
        news = pd.DataFrame({
            "published_at": pd.date_range("2026-01-01", periods=100, freq="min"),
            "news_id": [str(i) for i in range(100)],
        })
        with self.assertRaises(ValueError):
            validate_news_quality(news, min_rows=30, max_daily_share=0.50)


class BacktestTest(unittest.TestCase):
    def test_signal_is_lagged_one_day(self):
        prices = pd.DataFrame({
            "date": pd.date_range("2026-01-01", periods=4, freq="D"),
            "close": [100.0, 101.0, 102.0, 103.0],
        })
        signals = pd.DataFrame({
            "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
            "signal": [1.0, -1.0, 1.0],
        })
        equity, trades, metrics = run_backtest(prices, signals, theta=0.1, cost=0.0)
        self.assertEqual(equity.loc[0, "position"], 0.0)
        self.assertEqual(equity.loc[1, "position"], 1.0)
        self.assertEqual(equity.loc[2, "position"], 0.0)
        self.assertEqual(equity.loc[3, "position"], 1.0)
        self.assertEqual(metrics["strategy"]["trade_count"], 3)

    def test_return_uses_current_position_only(self):
        prices = pd.DataFrame({
            "date": pd.date_range("2026-01-01", periods=3, freq="D"),
            "close": [100.0, 110.0, 99.0],
        })
        signals = pd.DataFrame({"date": pd.to_datetime(["2026-01-02"]), "signal": [1.0]})
        equity, _, _ = run_backtest(prices, signals, theta=0.1, cost=0.0)
        self.assertAlmostEqual(equity.loc[2, "strategy_return"], -0.10, places=8)

    def test_win_rate_uses_current_position_return(self):
        prices = pd.DataFrame({
            "date": pd.date_range("2026-01-01", periods=3, freq="D"),
            "close": [100.0, 110.0, 99.0],
        })
        signals = pd.DataFrame({"date": pd.to_datetime(["2026-01-01", "2026-01-02"]), "signal": [1.0, -1.0]})
        _, _, metrics = run_backtest(prices, signals, theta=0.1, cost=0.0)
        self.assertAlmostEqual(metrics["strategy"]["win_rate"], 1.0)

    def test_ewma_smoothing_fills_missing_calendar_days(self):
        daily = pd.DataFrame({
            "date": pd.to_datetime(["2026-01-01", "2026-01-03"]),
            "signal": [1.0, -1.0],
        })
        out = smooth_daily_signal(daily, alpha=0.5, start="2026-01-01", end="2026-01-03")
        self.assertEqual(len(out), 3)
        self.assertAlmostEqual(out.loc[0, "signal"], 1.0)
        self.assertAlmostEqual(out.loc[1, "signal"], 0.5)
        self.assertAlmostEqual(out.loc[2, "signal"], -0.25)

    def test_event_signal_only_uses_previous_calendar_day(self):
        prices = pd.DataFrame({
            "date": pd.date_range("2026-01-01", periods=4, freq="D"),
            "open": [100.0] * 4,
            "close": [100.0, 101.0, 102.0, 103.0],
        })
        news = pd.DataFrame({
            "published_at": pd.to_datetime(["2026-01-02 10:00:00"]),
            "news_id": ["n1"],
            "sentiment_score": [1.0],
            "trend_signal": [1],
            "confidence": [1.0],
        })
        signal = build_event_signal(news, prices, half_life=1.0)
        signal = signal.set_index("date")
        self.assertEqual(signal.loc["2026-01-02", "signal_t_minus_1"], 0.0)
        self.assertGreater(signal.loc["2026-01-03", "signal_t_minus_1"], 0.49)

    def test_event_backtest_executes_at_next_open(self):
        prices = pd.DataFrame({
            "date": pd.date_range("2026-01-01", periods=4, freq="D"),
            "open": [100.0, 100.0, 100.0, 100.0],
            "close": [100.0, 102.0, 104.0, 100.0],
        })
        news = pd.DataFrame({
            "published_at": pd.to_datetime(["2026-01-01 10:00:00"]),
            "news_id": ["n1"],
            "sentiment_score": [1.0],
            "trend_signal": [1],
            "confidence": [1.0],
        })
        equity, trades, metrics, _ = run_event_backtest(
            prices, news, theta=0.2, hold_days=1, half_life=1.0, cost=0.0
        )
        self.assertEqual(equity.loc[0, "position"], 0.0)
        self.assertEqual(equity.loc[1, "position"], 1.0)
        self.assertAlmostEqual(equity.loc[1, "strategy_return"], 0.02, places=8)
        self.assertEqual(trades.iloc[0]["execution"], "next_open")
        self.assertEqual(metrics["execution"], "next_open")


if __name__ == "__main__":
    unittest.main()
