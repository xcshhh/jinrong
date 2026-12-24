from __future__ import annotations

import math
import re

import pandas as pd


POSITIVE_TERMS = [
    "上涨", "大涨", "涨停", "创新高", "新高", "反弹", "走强", "回暖", "企稳", "回升",
    "增长", "增持", "增资", "扩容", "扩张", "改善", "提升", "上调", "超预期", "好于预期",
    "盈利", "净利润增长", "扭亏", "增收", "降本增效", "分红", "派息", "回购", "中标", "签约",
    "获批", "突破", "量产", "交付", "扩产", "投产", "合作", "战略合作", "利好", "受益", "提振",
    "支持", "鼓励", "刺激", "降息", "降准", "宽松", "流入", "净流入", "买入", "推荐", "看好",
    "龙头", "领先", "优势", "景气", "复苏", "活跃", "繁荣", "稳健", "稳定", "安全", "保障",
    "成功", "完成", "创新", "升级", "优化", "赋能", "拓宽", "打开空间", "积极", "乐观", "信心",
    "强劲", "亮眼", "抢眼", "加速", "加快", "扩大", "提高", "攀升", "飙升", "拉升", "上涨空间",
    "政策红利", "业绩预增", "订单增长", "需求旺盛", "供不应求", "价格上调", "毛利率提升", "估值修复",
    "长期价值", "价值重估", "资金关注", "机构调研", "北向资金", "主力流入", "温和上涨", "稳中向好",
    "订单饱满", "产能提升", "毛利率改善", "业绩预增", "扭亏为盈", "首次盈利", "增持计划",
    "拟回购", "股份回购", "现金分红", "特别分红", "核心产品", "放量增长", "需求恢复", "价格企稳",
    "市场占有率提升", "降本增效", "经营改善", "现金流改善", "资产质量改善", "政策支持", "行业景气",
    "机构上调", "目标价上调", "盈利预测上调", "股东增持", "员工持股", "股权激励", "重大合同",
]

NEGATIVE_TERMS = [
    "下跌", "大跌", "跌停", "创新低", "新低", "回落", "走弱", "承压", "恶化", "下滑",
    "下降", "减持", "减资", "收缩", "萎缩", "亏损", "净利润下降", "预亏", "低于预期", "不及预期",
    "下调", "降级", "风险", "违约", "债务", "爆雷", "逾期", "处罚", "调查", "立案", "警示", "退市",
    "召回", "事故", "诉讼", "冻结", "破产", "裁员", "关停", "停产", "限产", "流失", "终止",
    "利空", "冲击", "打压", "收紧", "加息", "流出", "净流出", "卖出", "看空", "悲观", "担忧",
    "疲软", "低迷", "疲弱", "低迷", "波动", "震荡", "回调", "暴跌", "跳水", "杀跌", "缩水",
    "低于", "减少", "缩减", "下降空间", "业绩预减", "订单下降", "需求疲弱", "供过于求", "价格下调",
    "毛利率下降", "估值过高", "泡沫", "拥挤", "抛售", "解禁", "质押", "商誉减值", "计提减值",
    "监管处罚", "违规", "造假", "失信", "延期", "失败", "取消", "搁置", "风险提示", "不确定性",
    "业绩预减", "由盈转亏", "首次亏损", "业绩变脸", "商誉暴雷", "大股东减持", "股东减持", "清仓减持",
    "监管问询", "立案调查", "债务违约", "退市风险", "资金链紧张", "经营恶化", "现金流恶化", "资产减值",
    "需求下降", "订单下滑", "价格战", "毛利率下滑", "库存压力", "产能过剩", "核心产品下滑", "目标价下调",
    "盈利预测下调", "机构下调", "风险暴露", "安全事故", "环保处罚", "重大诉讼", "控制权变更",
]

NEGATIONS = ["不", "未", "无", "没有", "并未", "并非", "难以", "尚未", "不再", "否认", "避免", "未出现"]

# Degree adverbs adjust the strength of a nearby financial sentiment term.
INTENSIFIERS = {
    "大幅": 1.45, "显著": 1.35, "明显": 1.25, "强劲": 1.35, "暴增": 1.55,
    "暴降": 1.55, "骤降": 1.5, "小幅": 0.75, "略": 0.7, "轻微": 0.65,
    "持续": 1.15, "首次": 1.2, "超预期": 1.35, "不及预期": 1.35,
}

EVENT_RULES = [
    (r"业绩预增|扭亏为盈|首次盈利|净利润.{0,4}增长", 1.2, 1),
    (r"业绩预减|由盈转亏|首次亏损|净利润.{0,4}下降", 1.2, -1),
    (r"拟回购|增持计划|中标|获批|战略合作", 1.0, 1),
    (r"立案调查|监管处罚|债务违约|退市风险|大股东减持", 1.2, -1),
]


def _term_weight(term: str) -> float:
    return min(2.2, 1.0 + 0.25 * max(0, len(term) - 2))


def _is_negated(text: str, start: int) -> bool:
    prefix = text[max(0, start - 4):start]
    return any(neg in prefix for neg in NEGATIONS)


def _intensity(text: str, start: int) -> float:
    prefix = text[max(0, start - 6):start]
    for word, factor in INTENSIFIERS.items():
        if word in prefix:
            return factor
    return 1.0


def _weighted_hits(text: str, terms: list[str], title: bool) -> float:
    score = 0.0
    multiplier = 1.35 if title else 1.0
    for term in terms:
        start = 0
        while True:
            idx = text.find(term, start)
            if idx < 0:
                break
            negated = _is_negated(text, idx)
            score += _term_weight(term) * multiplier * _intensity(text, idx) * (-1 if negated else 1)
            start = idx + len(term)
    return score


def score_text(title: str, content: str = "") -> dict:
    title = str(title or "")
    content = str(content or "")
    text = f"{title} {content}"
    pos_hits = _weighted_hits(title, POSITIVE_TERMS, True) + _weighted_hits(content, POSITIVE_TERMS, False)
    neg_hits = _weighted_hits(title, NEGATIVE_TERMS, True) + _weighted_hits(content, NEGATIVE_TERMS, False)

    # A few financially meaningful phrase-level corrections.
    if re.search(r"(不及|低于|好于|超出).{0,4}预期", text):
        if re.search(r"不及|低于", text):
            neg_hits += 1.2
        elif re.search(r"好于|超出", text):
            pos_hits += 1.2
    if re.search(r"(同比|环比).{0,6}(增长|上升|提升)", text):
        pos_hits += 0.8
    if re.search(r"(同比|环比).{0,6}(下降|下滑|减少)", text):
        neg_hits += 0.8
    for pattern, weight, direction in EVENT_RULES:
        if re.search(pattern, text):
            if direction > 0:
                pos_hits += weight
            else:
                neg_hits += weight

    pos_hits = max(0.0, pos_hits)
    neg_hits = max(0.0, neg_hits)
    raw = (pos_hits - neg_hits) / (pos_hits + neg_hits + 1.0)
    score = math.tanh(raw * 1.4)
    if score >= 0.16:
        label = 1
        name = "利好"
    elif score <= -0.16:
        label = -1
        name = "利空"
    else:
        label = 0
        name = "中性"
    evidence = pos_hits + neg_hits
    confidence = min(1.0, (1.0 - math.exp(-evidence / 2.5)) * (0.4 + 0.6 * abs(score)))
    return {
        "sentiment_score": round(float(score), 6),
        "trend_signal": label,
        "sentiment_label": name,
        "confidence": round(float(confidence), 4),
        "positive_terms": round(float(pos_hits), 4),
        "negative_terms": round(float(neg_hits), 4),
    }


def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    scores = out.apply(lambda r: score_text(r.get("title", ""), r.get("content", "")), axis=1)
    score_df = pd.DataFrame(list(scores), index=out.index)
    return pd.concat([out, score_df], axis=1)


def lexicon_size() -> dict[str, int]:
    return {"positive_terms": len(set(POSITIVE_TERMS)), "negative_terms": len(set(NEGATIVE_TERMS)), "negations": len(set(NEGATIONS))}
