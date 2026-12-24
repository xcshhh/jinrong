from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from news_quant.config import ARTIFACTS_DIR, DB_PATH, TABLES_DIR
from news_quant.sentiment import score_text

app = FastAPI(title="金融新闻情感量化 API", version="1.0.0", description="新闻查询、情感分析、模型对比与回测结果接口")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class AnalyzeRequest(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    content: str = Field(default="", max_length=5000)


def load_json(name: str) -> dict:
    return json.loads((ARTIFACTS_DIR / name).read_text(encoding="utf-8"))


@app.get("/health")
def health():
    return {"status": "ok", "database_exists": DB_PATH.exists()}


@app.get("/api/summary")
def summary():
    return load_json("summary.json")


@app.get("/api/news")
def news(limit: int = Query(50, ge=1, le=500), label: int | None = Query(None, ge=-1, le=1), start: str | None = None, end: str | None = None):
    if not DB_PATH.exists():
        raise HTTPException(503, "database not found; run the pipeline first")
    clauses = []
    params: list = []
    if label is not None:
        clauses.append("trend_signal = ?")
        params.append(label)
    if start:
        clauses.append("published_at >= ?")
        params.append(start)
    if end:
        clauses.append("published_at <= ?")
        params.append(end + " 23:59:59")
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    sql = "SELECT news_id,published_at,title,source,url,trend_signal,sentiment_score FROM news" + where + " ORDER BY published_at DESC LIMIT ?"
    params.append(limit)
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql(sql, conn, params=params)
    return df.to_dict(orient="records")


@app.get("/api/model-comparison")
def model_comparison():
    df = pd.read_csv(TABLES_DIR / "model_comparison.csv")
    return df.astype(object).where(pd.notna(df), None).to_dict(orient="records")


@app.get("/api/backtest")
def backtest(limit: int = Query(2000, ge=1, le=10000)):
    if not DB_PATH.exists():
        raise HTTPException(503, "database not found")
    with sqlite3.connect(DB_PATH) as conn:
        equity = pd.read_sql("SELECT * FROM backtest_equity ORDER BY date LIMIT ?", conn, params=[limit])
    return {"summary": load_json("backtest_summary.json"), "equity": equity.to_dict(orient="records")}


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    return score_text(req.title, req.content)


@app.get("/api/database")
def database():
    if not DB_PATH.exists():
        raise HTTPException(503, "database not found")
    with sqlite3.connect(DB_PATH) as conn:
        tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name", conn)["name"].tolist()
        counts = {t: int(pd.read_sql(f'SELECT COUNT(*) AS n FROM "{t}"', conn).iloc[0, 0]) for t in tables}
    return {"path": str(DB_PATH), "tables": counts}
