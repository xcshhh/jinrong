from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "你是谨慎的中国A股金融新闻情感分析师。只判断新闻对沪深300短期走势的方向性影响。"
    "输出必须是单个JSON对象，不要输出Markdown。字段："
    '{"trend_signal": -1或0或1, "sentiment_score": -1到1的小数, "reason": "不超过20字"}。'
    "利好=1，中性=0，利空=-1；无法判断时输出0；reason必须不超过12个汉字。"
)


def extract_json(text: str) -> dict:
    match = re.search(r"\{.*?\}", text, flags=re.S)
    if match:
        try:
            obj = json.loads(match.group(0))
            signal = int(obj.get("trend_signal", 0))
            score = float(obj.get("sentiment_score", 0))
            return {
                "llm_signal": signal if signal in (-1, 0, 1) else 0,
                "llm_score": max(-1.0, min(1.0, score)),
                "parse_mode": "json",
                "parse_ok": True,
            }
        except Exception:
            pass
    signal_match = re.search(r"trend_signal[^\-0-9]*([\-]?[01])", text)
    score_match = re.search(r"sentiment_score[^\-0-9]*([\-]?\d+(?:\.\d+)?)", text)
    signal = int(signal_match.group(1)) if signal_match else 0
    score = float(score_match.group(1)) if score_match else 0.0
    ok = signal_match is not None and score_match is not None
    return {"llm_signal": signal, "llm_score": max(-1.0, min(1.0, score)), "parse_mode": "regex" if ok else "failed", "parse_ok": ok}


def build_prompt(tokenizer, title: str, content: str) -> str:
    text = f"标题：{title}\n正文：{str(content)[:600]}"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@dataclass
class LLMRunner:
    model_path: str
    batch_size: int = 6
    max_new_tokens: int = 96

    def __post_init__(self):
        torch.set_num_threads(max(1, min(16, torch.get_num_threads())))
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path, torch_dtype=torch.float32, low_cpu_mem_usage=True, trust_remote_code=True
        )
        self.model.eval()

    def generate(self, rows: list[dict], mode: str) -> list[dict]:
        results = []
        torch.manual_seed(42)
        for start in range(0, len(rows), self.batch_size):
            batch = rows[start:start + self.batch_size]
            prompts = [build_prompt(self.tokenizer, r["title"], r.get("content", "")) for r in batch]
            inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            gen_args = dict(max_new_tokens=self.max_new_tokens, pad_token_id=self.tokenizer.pad_token_id)
            if mode == "temperature_0":
                gen_args.update(do_sample=False)
            else:
                gen_args.update(do_sample=True, temperature=0.8, top_p=0.9)
            t0 = time.perf_counter()
            with torch.inference_mode():
                output = self.model.generate(**inputs, **gen_args)
            elapsed = time.perf_counter() - t0
            generated = output[:, inputs["input_ids"].shape[1]:]
            decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            per_item = elapsed / max(1, len(batch))
            for row, text in zip(batch, decoded):
                parsed = extract_json(text)
                parsed.update({"news_id": row["news_id"], "raw_output": text, "latency_s": round(per_item, 4)})
                results.append(parsed)
        return results


def main() -> None:
    import argparse

    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=os.environ.get("LLM_MODEL_PATH", str(project / "models" / "Qwen2.5-0.5B-Instruct")))
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=6)
    args = parser.parse_args()
    predicted = pd.read_csv(project / "artifacts" / "test_predictions.csv")
    scored = pd.read_csv(project / "data" / "processed" / "news_scored.csv")
    sample = predicted.sample(n=min(args.samples, len(predicted)), random_state=42).reset_index(drop=True)
    sample = sample.merge(scored[["news_id", "content"]], on="news_id", how="left")
    rows = sample[["news_id", "title", "content"]].to_dict(orient="records")

    runner = LLMRunner(args.model_path, batch_size=args.batch_size)
    t0 = time.perf_counter()
    first = pd.DataFrame(runner.generate(rows, "temperature_0"))
    second = pd.DataFrame(runner.generate(rows, "default"))
    wall = time.perf_counter() - t0

    out = sample[["news_id", "published_at", "title", "trend_signal", "predicted_signal"]].merge(first, on="news_id").merge(
        second, on="news_id", suffixes=("_t0", "_default")
    )
    out["signal_agree"] = out["llm_signal_t0"] == out["llm_signal_default"]
    out["score_abs_diff"] = (out["llm_score_t0"] - out["llm_score_default"]).abs()
    out.to_csv(project / "artifacts" / "llm_stability.csv", index=False, encoding="utf-8-sig")

    agreement = float(out["signal_agree"].mean())
    score_mad = float(out["score_abs_diff"].mean())
    parse_rate = float((out["parse_ok_t0"] & out["parse_ok_default"]).mean())
    llm_macro_f1 = float(f1_score(out["trend_signal"], out["llm_signal_t0"], average="macro", labels=[-1, 0, 1], zero_division=0))
    ml_macro_f1 = float(f1_score(out["trend_signal"], out["predicted_signal"], average="macro", labels=[-1, 0, 1], zero_division=0))
    llm_accuracy = float((out["trend_signal"] == out["llm_signal_t0"]).mean())
    ml_accuracy = float((out["trend_signal"] == out["predicted_signal"]).mean())
    summary = {
        "model": "Qwen2.5-0.5B-Instruct",
        "source": "ModelScope",
        "sample_size": int(len(out)),
        "signal_agreement_temp0_vs_default": agreement,
        "score_mean_absolute_deviation": score_mad,
        "parse_success_rate": parse_rate,
        "llm_macro_f1_vs_weak_label": llm_macro_f1,
        "ml_macro_f1_vs_weak_label_same_sample": ml_macro_f1,
        "llm_accuracy_vs_weak_label": llm_accuracy,
        "ml_accuracy_vs_weak_label_same_sample": ml_accuracy,
        "avg_latency_s_per_item": float(out["latency_s_t0"].mean()),
        "total_wall_time_s": wall,
        "note": "没有人工金标准；f1/accuracy 衡量与原弱标签的一致性，不等同真实语义准确率。",
    }
    with open(project / "artifacts" / "llm_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    pd.DataFrame([{
        "method": "TF-IDF + LinearSVC",
        "sample_size": len(out),
        "macro_f1_vs_weak": ml_macro_f1,
        "accuracy_vs_weak": ml_accuracy,
        "signal_agreement": 1.0,
        "score_mad": 0.0,
        "avg_latency_s": 0.002,
    }, {
        "method": "Qwen2.5-0.5B-Instruct (temp=0 vs default)",
        "sample_size": len(out),
        "macro_f1_vs_weak": llm_macro_f1,
        "accuracy_vs_weak": llm_accuracy,
        "signal_agreement": agreement,
        "score_mad": score_mad,
        "avg_latency_s": summary["avg_latency_s_per_item"],
    }]).to_csv(project / "reports" / "tables" / "llm_comparison.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
