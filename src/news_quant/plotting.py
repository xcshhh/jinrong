from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager

from .config import FIGURES_DIR


def setup_style() -> None:
    for candidate in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"]:
        if Path(candidate).exists():
            font_manager.fontManager.addfont(candidate)
            name = font_manager.FontProperties(fname=candidate).get_name()
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    sns.set_theme(style="whitegrid", font=plt.rcParams["font.sans-serif"][0])


def _save(fig, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def data_overview(news: pd.DataFrame, prices: pd.DataFrame) -> Path:
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.8, 1]})
    daily = news.assign(date=pd.to_datetime(news["published_at"]).dt.normalize()).groupby("date").size()
    axes[0].plot(daily.index, daily.values, color="#2563eb", linewidth=1.4)
    axes[0].fill_between(daily.index, daily.values, alpha=0.16, color="#2563eb")
    axes[0].set_title("新闻日度发布数量")
    axes[0].set_ylabel("条数")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    counts = news["sentiment_label"].value_counts().reindex(["利空", "中性", "利好"], fill_value=0)
    colors = ["#dc2626", "#64748b", "#16a34a"]
    axes[1].bar(counts.index, counts.values, color=colors)
    axes[1].set_title("弱标签类别分布")
    axes[1].set_ylabel("条数")
    for i, v in enumerate(counts.values):
        axes[1].text(i, v, str(int(v)), ha="center", va="bottom")
    return _save(fig, "data_overview.png")


def sentiment_timeline(news: pd.DataFrame) -> Path:
    setup_style()
    daily = news.assign(date=pd.to_datetime(news["published_at"]).dt.normalize()).groupby("date").agg(
        score=("sentiment_score", "mean"), count=("news_id", "count")
    ).reset_index()
    fig, ax1 = plt.subplots(figsize=(12, 4.8))
    ax1.bar(daily["date"], daily["count"], color="#bfdbfe", width=1.0, label="新闻数量")
    ax1.set_ylabel("新闻数量")
    ax2 = ax1.twinx()
    ax2.plot(daily["date"], daily["score"], color="#dc2626", linewidth=1.6, label="平均情感分")
    ax2.axhline(0, color="#64748b", linewidth=0.8, linestyle="--")
    ax2.set_ylabel("平均情感分")
    ax2.set_ylim(-0.8, 0.8)
    ax1.set_title("新闻情感日度走势")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    return _save(fig, "sentiment_timeline.png")


def model_results(metrics: pd.DataFrame, cm: pd.DataFrame) -> Path:
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    x = np.arange(len(metrics))
    axes[0].bar(x - 0.18, metrics["macro_f1"], width=0.36, label="Macro-F1", color="#2563eb")
    axes[0].bar(x + 0.18, metrics["accuracy"], width=0.36, label="Accuracy", color="#93c5fd")
    axes[0].set_xticks(x, metrics["model"], rotation=12)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("机器学习基线模型对比")
    axes[0].legend()
    for i, row in metrics.reset_index(drop=True).iterrows():
        axes[0].text(i - 0.18, row["macro_f1"] + 0.02, f'{row["macro_f1"]:.3f}', ha="center", fontsize=8)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[1])
    axes[1].set_title("最佳模型混淆矩阵")
    return _save(fig, "model_comparison.png")


def backtest_charts(equity: pd.DataFrame, sensitivity: pd.DataFrame) -> Path:
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax = axes[0, 0]
    ax.plot(equity["date"], equity["strategy_equity"], label="情感策略", color="#dc2626", linewidth=1.8)
    ax.plot(equity["date"], equity["benchmark_equity"], label="Buy & Hold", color="#2563eb", linewidth=1.6)
    ax.set_title("策略净值曲线")
    ax.set_ylabel("净值")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    ax = axes[0, 1]
    ax.fill_between(equity["date"], equity["strategy_drawdown"], 0, color="#dc2626", alpha=0.25, label="情感策略")
    ax.fill_between(equity["date"], equity["benchmark_drawdown"], 0, color="#2563eb", alpha=0.18, label="Buy & Hold")
    ax.set_title("回撤对比")
    ax.set_ylabel("回撤")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    ax = axes[1, 0]
    ax.plot(equity["date"], equity["signal_t_minus_1"], color="#7c3aed", linewidth=1.2)
    ax.axhline(0, color="#64748b", linewidth=0.7)
    ax.set_title("T-1 新闻信号（次日开盘执行）")
    ax.set_ylabel("信号")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    ax = axes[1, 1]
    ax.plot(sensitivity["threshold"], sensitivity["annual_return"], marker="o", color="#dc2626", label="年化收益")
    ax.plot(sensitivity["threshold"], sensitivity["sharpe_ratio"], marker="s", color="#2563eb", label="夏普比率")
    ax.set_title("情绪阈值敏感性")
    ax.set_xlabel("阈值 θ")
    ax.legend()
    return _save(fig, "backtest_results.png")


def variant_comparison(equity: pd.DataFrame, metrics: pd.DataFrame) -> Path:
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.7, 1]})
    pivot = equity.pivot(index="date", columns="variant", values="strategy_equity").sort_index()
    colors = {
        "基线：Buy & Hold（次日开盘买入）": "#0f172a",
        "A：弱信号+1日持有": "#7c3aed",
        "B：EWMA平滑+1日持有": "#16a34a",
        "C：选中方案（EWMA+3日事件窗口）": "#dc2626",
    }
    for name in pivot.columns:
        axes[0].plot(pivot.index, pivot[name], label=name, color=colors.get(name), linewidth=1.7)
    axes[0].set_title("情感策略版本净值对比")
    axes[0].set_ylabel("净值")
    axes[0].legend(fontsize=8)
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    x = np.arange(len(metrics))
    axes[1].bar(x - 0.2, metrics["total_return"], width=0.4, color="#2563eb", label="累计收益")
    axes[1].bar(x + 0.2, metrics["sharpe_ratio"], width=0.4, color="#f59e0b", label="夏普比率")
    label_map = {
        "基线：Buy & Hold（次日开盘买入）": "B&H",
        "A：弱信号+1日持有": "A",
        "B：EWMA平滑+1日持有": "B",
        "C：选中方案（EWMA+3日事件窗口）": "C",
    }
    axes[1].set_xticks(x, [label_map.get(v, v) for v in metrics["variant"]])
    axes[1].axhline(0, color="#64748b", linewidth=0.8)
    axes[1].set_title("版本收益与夏普")
    axes[1].legend(fontsize=8)
    return _save(fig, "variant_comparison.png")
