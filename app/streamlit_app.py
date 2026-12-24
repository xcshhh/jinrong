from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from news_quant.config import ARTIFACTS_DIR, DB_PATH, MODELS_DIR, REPORTS_DIR, SINGLE_STOCK_MODE, TABLES_DIR, TRACK_NAME, TRACK_SYMBOL
from news_quant.sentiment import score_text

CLEANING_STAT_LABELS = {
    "raw_rows": "原始记录数",
    "after_valid_time": "有效时间记录数",
    "after_date_filter": "时间筛选后记录数",
    "after_text_filter": "文本筛选后记录数",
    "removed_title_time_duplicates": "标题+时间重复数",
    "removed_url_duplicates": "链接重复数",
    "removed_content_duplicates": "正文重复数",
    "clean_rows": "清洗后记录数",
    "removed_rows": "总剔除数",
    "quality_news_rows": "质量校验新闻数",
    "quality_news_days": "有效新闻日期数",
    "quality_news_start": "新闻开始时间",
    "quality_news_end": "新闻结束时间",
    "quality_max_daily_share": "最大单日占比",
    "quality_span_days": "新闻时间跨度（天）",
}
SOURCE_LABELS = {
    "eastmoney_search_贵州茅台": "东方财富检索：贵州茅台",
    "eastmoney_search_600519": "东方财富检索：600519",
    "cninfo_announcement": "巨潮资讯公告",
    "eastmoney_research": "东方财富研报",
}

st.set_page_config(page_title="金融新闻情感量化系统", page_icon="📈", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1500px;}
[data-testid="stMetric"] {background: white; border: 1px solid #e5e7eb; padding: 14px 16px; border-radius: 12px; box-shadow: 0 2px 10px rgba(15,23,42,.04);}
[data-testid="stMetricLabel"] {color: #64748b;}
.hero {padding: 22px 26px; border-radius: 16px; background: linear-gradient(120deg,#0f172a,#1e3a8a); color:white; margin-bottom:18px;}
.hero h1 {margin:0; font-size:1.85rem;} .hero p {margin:.45rem 0 0; color:#dbeafe;}
.note {padding:12px 15px; border-left:4px solid #2563eb; background:#eff6ff; border-radius:6px; color:#1e3a8a;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=10, show_spinner=False)
def load_csv(path: str, parse_dates: tuple[str, ...] = ()) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=list(parse_dates))


@st.cache_data(ttl=10, show_spinner=False)
def load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_model():
    path = MODELS_DIR / "sentiment_model.joblib"
    return joblib.load(path) if path.exists() else None


news = load_csv(str(ROOT / "data" / "processed" / "news_scored.csv"), ("published_at",))
summary = load_json(str(ARTIFACTS_DIR / "summary.json"))
model_table = load_csv(str(TABLES_DIR / "model_comparison.csv"))
bt_table = load_csv(str(TABLES_DIR / "backtest_metrics.csv"))
equity = load_csv(str(ARTIFACTS_DIR / "backtest_equity.csv"), ("date",))
sensitivity = load_csv(str(TABLES_DIR / "threshold_sensitivity.csv"))
trades = load_csv(str(ARTIFACTS_DIR / "trades.csv"), ("date",)) if (ARTIFACTS_DIR / "trades.csv").exists() else pd.DataFrame()
llm_table = load_csv(str(TABLES_DIR / "llm_comparison.csv")) if (TABLES_DIR / "llm_comparison.csv").exists() else pd.DataFrame()
llm_summary = load_json(str(ARTIFACTS_DIR / "llm_summary.json")) if (ARTIFACTS_DIR / "llm_summary.json").exists() else {}
variant_table = load_csv(str(TABLES_DIR / "variant_metrics.csv")) if (TABLES_DIR / "variant_metrics.csv").exists() else pd.DataFrame()

with st.sidebar:
    st.markdown("## 📈 新闻情感量化")
    st.caption("数据 → 情感 → 信号 → 回测")
    page = st.radio("功能导航", ["数据概览", "情感分析", "回测结果", "数据库记录"], label_visibility="collapsed")
    st.divider()
    st.caption(f"新闻 {len(news):,} 条  ")
    st.caption(f"行情 {len(equity):,} 个交易日")
    st.caption("数据源：AkShare / 东方财富 / 腾讯行情")
    if st.button("刷新数据", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

asset_label = f"{TRACK_NAME}（{TRACK_SYMBOL}）" if SINGLE_STOCK_MODE else "沪深300"
st.markdown(f"""
<div class="hero">
<h1>基于新闻情感信号的{asset_label}量化回测与系统实现</h1>
<p>{asset_label} · 日频信号 · T-1 严格滞后 · 机器学习与本地大模型对照</p>
</div>
""", unsafe_allow_html=True)

if page == "数据概览":
    d = summary["data"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("清洗后新闻", f'{d["news_rows_clean"]:,}', f'原始 {d["news_rows_raw"]:,}')
    c2.metric("行情交易日", f'{d["price_rows"]:,}')
    c3.metric("新闻时间跨度", f'{d["news_start"][:7]} → {d["news_end"][:7]}')
    c4.metric("最大单日占比", f'{d.get("max_daily_share", 0):.1%}', f'剔除 {d["news_rows_raw"] - d["news_rows_clean"]:,} 条')

    st.subheader("数据质量与分布")
    st.image(str(REPORTS_DIR / "figures" / "data_overview.png"), use_container_width=True)

    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### 清洗流程")
        st.markdown("""
<div class="note">
空值/超短文本过滤 → 时间统一 → 正文缺失回填标题 → 标题+时间去重 → URL/正文去重 → 时间分布校验 → 交易日对齐。
所有统计均由 scripts/run_pipeline.py 从原始 CSV 重新计算；最大单日占比用于阻止“最后一天吞掉测试集”的数据源偏斜。
</div>
""", unsafe_allow_html=True)
        clean_stats = load_json(str(ARTIFACTS_DIR / "cleaning_stats.json"))
        stats_display = pd.DataFrame([clean_stats]).T.rename(columns={0: "数值"})
        stats_display.index = [CLEANING_STAT_LABELS.get(str(idx), str(idx)) for idx in stats_display.index]
        st.dataframe(stats_display, use_container_width=True)
    with right:
        st.markdown("#### 数据来源构成")
        source_counts = news["origin"].replace(SOURCE_LABELS).value_counts().rename_axis("来源").reset_index(name="条数")
        fig = px.pie(source_counts, names="来源", values="条数", hole=0.52, color_discrete_sequence=px.colors.sequential.Blues_r)
        fig.update_layout(height=330, margin=dict(l=5, r=5, t=20, b=5))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("新闻样本")
    view = news[["published_at", "title", "source", "sentiment_label", "sentiment_score", "trend_signal"]].sort_values("published_at", ascending=False)
    view_display = view.rename(columns={"published_at": "发布时间", "title": "新闻标题", "source": "来源", "sentiment_label": "情感标签", "sentiment_score": "情感分数", "trend_signal": "三类信号"})
    st.dataframe(view_display.head(100), use_container_width=True, height=380)
    st.download_button("下载清洗后数据 CSV", view.to_csv(index=False).encode("utf-8-sig"), "news_clean.csv", "text/csv")

elif page == "情感分析":
    s = summary["sentiment"]
    m = summary["model"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("利好", f'{s["positive"]:,}')
    c2.metric("中性", f'{s["neutral"]:,}')
    c3.metric("利空", f'{s["negative"]:,}')
    c4.metric("最佳宏平均F1", f'{m["macro_f1"]:.3f}', m["best_model"])

    st.subheader("情感走势与模型表现")
    st.image(str(REPORTS_DIR / "figures" / "sentiment_timeline.png"), use_container_width=True)
    st.image(str(REPORTS_DIR / "figures" / "model_comparison.png"), use_container_width=True)

    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### 模型对比表")
        show = model_table.copy()
        for col in ["accuracy", "macro_f1", "weighted_f1", "cv_macro_f1", "cv_std"]:
            if col in show.columns:
                show[col] = show[col].map(lambda x: f"{float(x):.4f}" if pd.notna(x) else "-")
        show = show.rename(columns={
            "model": "模型", "train_rows": "训练样本数", "test_rows": "测试样本数",
            "accuracy": "准确率", "macro_f1": "宏平均F1", "weighted_f1": "加权F1",
            "cv_macro_f1": "交叉验证宏平均F1", "cv_std": "交叉验证标准差",
        })
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.caption("按发布时间前 80% / 后 20% 切分，禁止随机切分；LinearSVC 的 min_df/ngram/C 仅在训练集内做时间序列交叉验证，测试集不参与调参。")
    with right:
        st.markdown("#### 在线情感试算")
        title = st.text_input("新闻标题", "公司业绩超预期，净利润同比增长并宣布回购")
        content = st.text_area("新闻正文（可选）", "机构认为需求旺盛，订单增长，估值有望修复。", height=100)
        if st.button("分析情感", type="primary"):
            lex = score_text(title, content)
            model = load_model()
            if model is not None:
                pred = int(model.predict([f"{title}。 {content}"])[0])
                names = {-1: "利空", 0: "中性", 1: "利好"}
                st.success(f"词典规则：{lex['sentiment_label']}  |  机器学习：{names[pred]}  |  分数：{lex['sentiment_score']:.3f}")
            else:
                st.info(f"词典规则：{lex['sentiment_label']}  |  分数：{lex['sentiment_score']:.3f}")

    if len(llm_table):
        st.subheader("ML / LLM 对比与稳定性")
        show_llm = llm_table.copy()
        for col in ["macro_f1_vs_weak", "accuracy_vs_weak", "signal_agreement", "score_mad"]:
            show_llm[col] = pd.to_numeric(show_llm[col], errors="coerce").map(lambda x: f"{x:.4f}")
        show_llm["avg_latency_s"] = pd.to_numeric(show_llm["avg_latency_s"], errors="coerce").map(lambda x: f"{x:.3f}")
        show_llm["method"] = show_llm["method"].replace({
            "TF-IDF + LinearSVC": "TF-IDF + 线性支持向量机",
            "Qwen2.5-0.5B-Instruct (temp=0 vs default)": "Qwen2.5-0.5B-Instruct（温度=0 与默认采样）",
        })
        show_llm = show_llm.rename(columns={
            "method": "方法", "sample_size": "样本数",
            "macro_f1_vs_weak": "弱标签宏平均F1", "accuracy_vs_weak": "弱标签准确率",
            "signal_agreement": "两次调用信号一致率", "score_mad": "两次调用情感分平均绝对偏差",
            "avg_latency_s": "平均耗时（秒/条）",
        })
        st.dataframe(show_llm, use_container_width=True, hide_index=True)
        st.caption("LLM 在同一批 50 条测试新闻上分别以温度=0 与默认采样各调用一次；指标为与原弱标签的一致性，不代表人工金标准准确率。")

    st.subheader("高置信度新闻样本")
    sample = news.sort_values("confidence", ascending=False)[["published_at", "title", "sentiment_label", "sentiment_score", "confidence", "source"]]
    st.dataframe(sample.head(50), use_container_width=True, height=300)

elif page == "回测结果":
    b = summary["backtest"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("策略累计收益", f'{b["strategy_total_return"]:.2%}', f'年化超额 {b["excess_annual_return"]:.2%}')
    c2.metric("策略年化波动", f'{bt_table.loc[0, "annual_volatility"]:.2%}')
    c3.metric("夏普比率", f'{b["strategy_sharpe"]:.2f}', f'基准 {b["benchmark_sharpe"]:.2f}')
    c4.metric("最大回撤", f'{b["strategy_max_drawdown"]:.2%}', f'基准 {b["benchmark_max_drawdown"]:.2%}')

    st.subheader("策略与买入持有基准对比")
    st.image(str(REPORTS_DIR / "figures" / "backtest_results.png"), use_container_width=True)

    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### 绩效指标")
        show = bt_table.copy()
        for col in ["total_return", "annual_return", "annual_volatility", "max_drawdown", "exposure", "win_rate"]:
            show[col] = show[col].map(lambda x: f"{x:.2%}")
        show["sharpe_ratio"] = show["sharpe_ratio"].map(lambda x: f"{x:.3f}")
        show["portfolio"] = show["portfolio"].replace({"strategy": "情感策略", "benchmark": "买入持有基准"})
        show = show.rename(columns={
            "portfolio": "组合", "total_return": "累计收益", "annual_return": "年化收益",
            "annual_volatility": "年化波动", "sharpe_ratio": "夏普比率", "max_drawdown": "最大回撤",
            "trade_count": "交易次数", "turnover": "换手率", "exposure": "持仓比例",
            "win_rate": "持仓日胜率", "trading_days": "交易日数",
        })
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.markdown("""
<div class="note"><b>无未来函数约束：</b>交易日 t 的信号只使用 t-1 及更早发布的新闻；在 t 日开盘成交。入场日只计开盘至收盘收益，退出日只计隔夜收益，并扣除单边 5bp 交易成本。</div>
""", unsafe_allow_html=True)
        periods = b.get("periods", {})
        if "holdout_strategy" in periods:
            hs, hb = periods["holdout_strategy"], periods["holdout_benchmark"]
            p1, p2, p3 = st.columns(3)
            p1.metric("留出期策略收益", f'{hs["total_return"]:.2%}', f'基准 {hb["total_return"]:.2%}')
            p2.metric("留出期夏普", f'{hs["sharpe_ratio"]:.2f}', f'基准 {hb["sharpe_ratio"]:.2f}')
            p3.metric("留出期最大回撤", f'{hs["max_drawdown"]:.2%}', f'基准 {hb["max_drawdown"]:.2%}')
    with right:
        st.markdown("#### 阈值敏感性")
        fig = px.line(sensitivity, x="threshold", y=["annual_return", "sharpe_ratio"], markers=True, title=None)
        fig.update_layout(height=320, legend_title="指标", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    if len(variant_table):
        st.subheader("策略版本对比")
        st.image(str(REPORTS_DIR / "figures" / "variant_comparison.png"), use_container_width=True)
        show_variant = variant_table.copy()
        for col in ["total_return", "annual_return", "annual_volatility", "max_drawdown", "exposure", "win_rate"]:
            if col in show_variant.columns:
                show_variant[col] = show_variant[col].map(lambda x: f"{float(x):.2%}")
        if "sharpe_ratio" in show_variant.columns:
            show_variant["sharpe_ratio"] = show_variant["sharpe_ratio"].map(lambda x: f"{float(x):.3f}")
        show_variant = show_variant.rename(columns={
            "variant": "策略版本", "signal_method": "信号规则",
            "total_return": "累计收益", "annual_return": "年化收益",
            "annual_volatility": "年化波动", "sharpe_ratio": "夏普比率",
            "max_drawdown": "最大回撤", "trade_count": "交易次数",
            "turnover": "换手率", "exposure": "持仓比例", "win_rate": "持仓日胜率",
            "trading_days": "交易日数",
        })
        st.dataframe(show_variant, use_container_width=True, hide_index=True)
        st.caption("所有版本均采用次日开盘执行。A=弱信号事件；B=指数加权移动平均平滑；C=指数加权移动平均+3日事件窗口，为开发期筛选后选定的改进方案。")

    st.subheader("交易记录")
    trades_display = trades.rename(columns={
        "date": "日期", "action": "交易动作", "price": "成交价格",
        "execution": "执行方式", "signal_t_minus_1": "前一日信号", "equity_after": "交易后净值",
    }).replace({"execution": {"next_open": "次日开盘"}})
    st.dataframe(trades_display.tail(100), use_container_width=True, height=300)

else:
    st.subheader("SQLite 数据库记录")
    st.markdown(f"数据库文件：{DB_PATH}")
    if DB_PATH.exists():
        with sqlite3.connect(DB_PATH) as conn:
            table_names = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name", conn)["name"].tolist()
            rows = []
            for table in table_names:
                count = pd.read_sql(f'SELECT COUNT(*) AS n FROM "{table}"', conn).iloc[0, 0]
                rows.append({"table": table, "rows": int(count)})
        c1, c2, c3 = st.columns(3)
        c1.metric("数据库表", len(table_names))
        news_count = next((r["rows"] for r in rows if r["table"] == "news"), 0)
        c2.metric("新闻记录", news_count)
        c3.metric("净值记录", int(len(equity)))
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        selected = st.selectbox("查看数据表", table_names, index=min(1, len(table_names) - 1))
        with sqlite3.connect(DB_PATH) as conn:
            preview = pd.read_sql(f'SELECT * FROM "{selected}" LIMIT 100', conn)
        st.dataframe(preview, use_container_width=True, height=430)
        with open(DB_PATH, "rb") as f:
            st.download_button("下载 SQLite 数据库", f.read(), "quant.db", "application/vnd.sqlite3")
    else:
        st.warning("数据库尚未生成，请先运行 scripts/run_pipeline.py")

st.caption("金融大数据分析与应用 · 综合设计项目 · 结果可由仓库脚本完整复现")
