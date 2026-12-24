from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import ARTIFACTS_DIR, DATA_PROCESSED, DATA_RAW, DB_PATH, MAX_NEWS_DAILY_SHARE, MIN_NEWS_ROWS


NEWS_COLUMNS = ["news_id", "published_at", "title", "content", "source", "url", "symbol", "origin"]
PRICE_COLUMNS = ["date", "open", "high", "low", "close", "volume", "amount"]


def stable_id(*parts: object) -> str:
    raw = "|".join("" if p is None else str(p) for p in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def _normalise_text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    s = str(value)
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("\u3000", " ").replace("\xa0", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def clean_news(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    df = raw.copy()
    for col in NEWS_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[NEWS_COLUMNS]
    df["title"] = df["title"].map(_normalise_text)
    df["content"] = df["content"].map(_normalise_text)
    df["source"] = df["source"].map(_normalise_text).replace("", "未知来源")
    df["symbol"] = df["symbol"].fillna("").astype(str).str.replace(r"\.0$", "", regex=True)
    df["origin"] = df["origin"].fillna("akshare").astype(str)
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")

    stats = {"raw_rows": int(len(df))}
    df = df.dropna(subset=["published_at"])
    stats["after_valid_time"] = int(len(df))
    df = df[(df["published_at"] >= "2025-01-01") & (df["published_at"] <= "2026-11-14 23:59:59")]
    stats["after_date_filter"] = int(len(df))
    df = df[df["title"].str.len() >= 4]
    df["content"] = df.apply(lambda r: r["content"] if len(r["content"]) >= 6 else r["title"], axis=1)
    df["text"] = (df["title"] + "。 " + df["content"]).str.strip()
    df = df[df["text"].str.len() >= 12]
    stats["after_text_filter"] = int(len(df))

    df["published_at"] = df["published_at"].dt.floor("s")
    df["title_key"] = df["title"].str.replace(r"[^\w\u4e00-\u9fff]", "", regex=True)
    df["time_key"] = df["published_at"].dt.strftime("%Y-%m-%d %H:%M")
    before = len(df)
    df = df.drop_duplicates(["title_key", "time_key"])
    stats["removed_title_time_duplicates"] = int(before - len(df))
    before = len(df)
    url = df["url"].fillna("").str.strip()
    df = df[~((url != "") & url.duplicated(keep="first"))]
    stats["removed_url_duplicates"] = int(before - len(df))
    before = len(df)
    df = df.drop_duplicates(["title", "content"], keep="first")
    stats["removed_content_duplicates"] = int(before - len(df))

    df["news_id"] = [stable_id(t, ts, u) for t, ts, u in zip(df["title"], df["published_at"], df["url"])]
    df = df.drop(columns=["title_key", "time_key"])
    df = df.sort_values("published_at").reset_index(drop=True)
    stats["clean_rows"] = int(len(df))
    stats["removed_rows"] = int(stats["raw_rows"] - len(df))
    return df, stats


def clean_prices(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    rename = {"日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount"}
    df = df.rename(columns=rename)
    if "date" not in df.columns:
        df = df.reset_index()
        for candidate in ("date", "日期", "index"):
            if candidate in df.columns:
                df = df.rename(columns={candidate: "date"})
                break
    if "date" not in df.columns:
        raise ValueError("price data must contain a date/日期 column")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ["open", "high", "low", "close", "volume", "amount"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "amount" not in df.columns:
        df["amount"] = 0.0
    df = df.dropna(subset=["date", "close"])
    df = df[(df["date"] >= "2025-01-01") & (df["date"] <= "2026-11-14")]
    for c in ["open", "high", "low"]:
        if c not in df.columns:
            df[c] = df["close"]
    if "volume" not in df.columns:
        df["volume"] = 0
    df = df[PRICE_COLUMNS].drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return df


def validate_news_quality(df: pd.DataFrame, min_rows: int = MIN_NEWS_ROWS, max_daily_share: float = MAX_NEWS_DAILY_SHARE) -> dict[str, float | int | str]:
    """Fail fast on the collection failure mode that caused a one-day test set."""
    if df.empty:
        raise ValueError("news dataset is empty")
    dates = pd.to_datetime(df["published_at"], errors="coerce")
    if dates.isna().any():
        raise ValueError("news dataset contains invalid published_at values")
    daily = dates.dt.normalize().value_counts()
    share = float(daily.iloc[0] / len(df))
    span_days = int((dates.max().normalize() - dates.min().normalize()).days)
    if len(df) < min_rows:
        raise ValueError(f"news dataset has {len(df)} rows, below required {min_rows}")
    if share > max_daily_share:
        raise ValueError(
            f"largest news day is {share:.1%} of rows (limit {max_daily_share:.0%}); "
            "the source is not sufficiently time-distributed"
        )
    if span_days < 180:
        raise ValueError(f"news history spans only {span_days} calendar days")
    return {
        "news_rows": int(len(df)),
        "news_days": int(len(daily)),
        "news_start": str(dates.min()),
        "news_end": str(dates.max()),
        "max_daily_share": round(share, 4),
        "span_days": span_days,
    }


def save_datasets(news_clean: pd.DataFrame, prices_clean: pd.DataFrame, clean_stats: dict) -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    news_clean.to_csv(DATA_PROCESSED / "news_clean.csv", index=False, encoding="utf-8-sig")
    prices_clean.to_csv(DATA_PROCESSED / "prices_clean.csv", index=False, encoding="utf-8-sig")
    with open(ARTIFACTS_DIR / "cleaning_stats.json", "w", encoding="utf-8") as f:
        json.dump(clean_stats, f, ensure_ascii=False, indent=2)


def write_database(news: pd.DataFrame, signals: pd.DataFrame, equity: pd.DataFrame, metrics: pd.DataFrame) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        news.to_sql("news", conn, if_exists="replace", index=False)
        signals.to_sql("daily_signals", conn, if_exists="replace", index=False)
        equity.to_sql("backtest_equity", conn, if_exists="replace", index=False)
        metrics.to_sql("model_metrics", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_news_date ON news(published_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_signal_date ON daily_signals(date)")
        conn.commit()


def dataframe_to_records(df: pd.DataFrame, limit: int = 200) -> list[dict]:
    out = df.head(limit).copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d %H:%M:%S")
    return out.where(pd.notna(out), None).to_dict(orient="records")
