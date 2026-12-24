from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from news_quant.config import DATA_RAW, PRICE_END, PRICE_START, STOCK_PRICE_ADJUST, TRACK_NAME, TRACK_SYMBOL, ensure_dirs
from news_quant.logging_utils import get_logger

log = get_logger("collector")

SEARCH_URL = "https://search-api-web.eastmoney.com/search/jsonp"
SEARCH_HEADERS = {
    "accept": "*/*",
    "accept-encoding": "gzip, deflate, br, zstd",
    "accept-language": "en,zh-CN;q=0.9,zh;q=0.8",
    "cache-control": "no-cache",
    "connection": "keep-alive",
    "host": "search-api-web.eastmoney.com",
    "pragma": "no-cache",
    "sec-ch-ua": '"Chromium";v="142", "Google Chrome";v="142", "Not_A Brand";v="99"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
    "sec-fetch-dest": "script",
    "sec-fetch-mode": "no-cors",
    "sec-fetch-site": "same-site",
    "user-agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36"
    ),
}


def retry_call(fn, name: str, retries: int = 2, wait: float = 2.0):
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= retries:
                log.warning("%s failed after %s attempts: %s", name, retries + 1, exc)
                return None
            time.sleep(wait * (attempt + 1))
    return None


def _jsonp_payload(text: str) -> dict:
    start, end = text.find("("), text.rfind(")")
    if start < 0 or end <= start:
        raise ValueError("invalid JSONP response")
    return json.loads(text[start + 1:end])


def _search_page(keyword: str, page: int, page_size: int = 10) -> list[dict]:
    """Fetch one Eastmoney search page.

    The endpoint silently returns zero records when pageSize > 10, which was the
    root cause of the previous collector only saving 10 stock-specific rows.
    """
    from akshare.utils import http

    page_size = min(max(int(page_size), 1), 10)
    timestamp = str(int(time.time() * 1000))
    callback = f"jQuery{timestamp}_{timestamp}"
    inner_param = {
        "uid": "",
        "keyword": keyword,
        "type": ["cmsArticleWebOld"],
        "client": "web",
        "clientType": "web",
        "clientVersion": "curr",
        "param": {
            "cmsArticleWebOld": {
                "searchScope": "ALL",
                "sort": "TIME",
                "pageIndex": page,
                "pageSize": page_size,
                "preTag": "<em>",
                "postTag": "</em>",
            }
        },
    }
    headers = dict(SEARCH_HEADERS)
    headers["referer"] = "https://so.eastmoney.com/news/s?keyword=" + urllib.parse.quote(keyword)
    response = http.curl_get(
        SEARCH_URL,
        params={
            "cb": callback,
            "param": json.dumps(inner_param, ensure_ascii=False),
            "_": timestamp,
        },
        headers=headers,
        timeout=30,
    )
    payload = _jsonp_payload(response.text)
    return payload.get("result", {}).get("cmsArticleWebOld", []) or []


def _clean_em_text(value: object) -> str:
    return re.sub(r"</?em>", "", str(value or "")).strip()


def collect_single_stock_news(
    symbol: str,
    name: str,
    pages: int = 150,
    page_size: int = 10,
) -> list[dict]:
    """Collect target-specific news by paginating code and company-name search."""
    records: list[dict] = []
    for keyword in [symbol, name]:
        empty_pages = 0
        for page in range(1, pages + 1):
            items = retry_call(
                lambda p=page, k=keyword: _search_page(k, p, page_size),
                f"search_{keyword}_page_{page}",
                retries=1,
                wait=0.8,
            )
            if not items:
                empty_pages += 1
                if empty_pages >= 1:
                    log.info("Search keyword %s finished at page %s", keyword, page)
                    break
                continue
            empty_pages = 0
            for item in items:
                code = str(item.get("code", "") or "")
                records.append({
                    "title": _clean_em_text(item.get("title", "")),
                    "content": _clean_em_text(item.get("content", "")),
                    "published_at": item.get("date", ""),
                    "url": f"http://finance.eastmoney.com/a/{code}.html" if code else "",
                    "source": item.get("mediaName", "东方财富"),
                    "symbol": symbol,
                    "origin": f"eastmoney_search_{keyword}",
                })
            if page % 20 == 0:
                log.info("Search %s page %s, collected=%s", keyword, page, len(records))
            time.sleep(0.12)
    return records


def collect_announcements(symbol: str) -> list[dict]:
    import akshare as ak

    df = retry_call(
        lambda: ak.stock_zh_a_disclosure_report_cninfo(
            symbol=symbol,
            market="沪深京",
            start_date=PRICE_START.replace("-", ""),
            end_date=PRICE_END.replace("-", ""),
        ),
        "cninfo_announcements",
        retries=1,
        wait=1.0,
    )
    if df is None or df.empty:
        return []
    df = df.rename(columns={"公告标题": "title", "公告时间": "published_at", "公告链接": "url"})
    df = df[["title", "published_at", "url"]].copy()
    df["content"] = df["title"]
    df["source"] = "巨潮资讯"
    df["symbol"] = symbol
    df["origin"] = "cninfo_announcement"
    return df.to_dict(orient="records")


def collect_research_reports(symbol: str) -> list[dict]:
    import akshare as ak

    df = retry_call(lambda: ak.stock_research_report_em(symbol=symbol), "eastmoney_research", retries=1)
    if df is None or df.empty:
        return []
    df = df.rename(columns={"报告名称": "title", "日期": "published_at", "机构": "source", "报告PDF链接": "url"})
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
    df = df[(df["published_at"] >= PRICE_START) & (df["published_at"] <= f"{PRICE_END} 23:59:59")]
    df = df[["title", "published_at", "url", "source"]].copy()
    df["content"] = df["title"]
    df["symbol"] = symbol
    df["origin"] = "eastmoney_research"
    return df.to_dict(orient="records")


def collect_prices() -> pd.DataFrame:
    import akshare as ak

    df = retry_call(
        lambda: ak.stock_zh_a_hist_tx(
            symbol=TRACK_SYMBOL,
            start_date=PRICE_START.replace("-", ""),
            end_date=PRICE_END.replace("-", ""),
            adjust=STOCK_PRICE_ADJUST,
        ),
        f"{TRACK_SYMBOL} price",
        retries=2,
        wait=2.0,
    )
    if df is None or df.empty:
        raise RuntimeError(f"Unable to obtain price data for {TRACK_SYMBOL} from Tencent source")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[(df["date"] >= PRICE_START) & (df["date"] <= PRICE_END)]
    if "amount" not in df.columns:
        df["amount"] = 0.0
    return df.reset_index(drop=True)


def _deduplicate_news(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
    df = df.dropna(subset=["published_at", "title"])
    df = df[df["title"].astype(str).str.strip().str.len() >= 4]
    df = df[(df["published_at"] >= f"{PRICE_START} 00:00:00") & (df["published_at"] <= f"{PRICE_END} 23:59:59")]
    url = df["url"].fillna("").astype(str).str.strip()
    df = df[~((url != "") & url.duplicated(keep="first"))]
    df = df.drop_duplicates(["title", "published_at"], keep="first")
    return df.sort_values("published_at").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=150, help="maximum search pages per keyword")
    parser.add_argument("--page-size", type=int, default=10, help="Eastmoney caps this at 10")
    parser.add_argument("--skip-news", action="store_true")
    args = parser.parse_args()
    ensure_dirs()
    DATA_RAW.mkdir(parents=True, exist_ok=True)

    prices = collect_prices()
    prices.to_csv(DATA_RAW / "prices_raw.csv", index=False, encoding="utf-8-sig")
    log.info("Prices saved: %s rows, %s to %s", len(prices), prices["date"].min().date(), prices["date"].max().date())

    if args.skip_news and (DATA_RAW / "news_raw.csv").exists():
        news = pd.read_csv(DATA_RAW / "news_raw.csv")
        log.info("Using existing raw news file: %s rows", len(news))
    else:
        records = collect_single_stock_news(TRACK_SYMBOL, TRACK_NAME, args.pages, args.page_size)
        records += collect_announcements(TRACK_SYMBOL)
        records += collect_research_reports(TRACK_SYMBOL)
        news = _deduplicate_news(pd.DataFrame(records))
        news.to_csv(DATA_RAW / "news_raw.csv", index=False, encoding="utf-8-sig")
        log.info("Raw news saved: %s rows", len(news))

    news = _deduplicate_news(news)
    daily_counts = news.groupby(news["published_at"].dt.normalize()).size()
    stats = {
        "single_stock_mode": True,
        "track_symbol": TRACK_SYMBOL,
        "track_name": TRACK_NAME,
        "news_pages_requested": args.pages,
        "news_rows": int(len(news)),
        "news_start": str(news["published_at"].min()),
        "news_end": str(news["published_at"].max()),
        "news_sources": news["origin"].value_counts().to_dict(),
        "news_days": int(len(daily_counts)),
        "max_news_per_day": int(daily_counts.max()) if len(daily_counts) else 0,
        "max_daily_share": round(float(daily_counts.max() / len(news)), 4) if len(news) else 0.0,
        "price_rows": int(len(prices)),
        "price_start": str(prices["date"].min().date()),
        "price_end": str(prices["date"].max().date()),
    }
    with open(DATA_RAW / "collection_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    log.info("Collection stats: %s", json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
