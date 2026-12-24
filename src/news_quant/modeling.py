from __future__ import annotations

import math

import jieba
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .config import LABELS, MODELS_DIR, RANDOM_STATE


def tokenize_zh(text: str) -> list[str]:
    return [w for w in jieba.lcut(str(text)) if w.strip()]


def time_split(df: pd.DataFrame, test_ratio: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values("published_at").reset_index(drop=True)
    cut = max(1, int(len(ordered) * (1 - test_ratio)))
    cut = min(cut, len(ordered) - 1)
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def make_features(
    min_df: int = 5,
    word_ngram: tuple[int, int] = (1, 1),
    char_ngram: tuple[int, int] = (2, 3),
) -> FeatureUnion:
    return FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                tokenizer=tokenize_zh,
                token_pattern=None,
                ngram_range=word_ngram,
                min_df=min_df,
                max_features=60000,
                sublinear_tf=True,
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=char_ngram,
                min_df=min_df,
                max_features=100000,
                sublinear_tf=True,
            ),
        ),
    ])


def make_pipeline(
    model,
    min_df: int = 5,
    word_ngram: tuple[int, int] = (1, 1),
    char_ngram: tuple[int, int] = (2, 3),
) -> Pipeline:
    return Pipeline([
        ("features", make_features(min_df=min_df, word_ngram=word_ngram, char_ngram=char_ngram)),
        ("model", model),
    ])


def tune_linear_svc(train: pd.DataFrame, n_splits: int = 4) -> tuple[dict, pd.DataFrame]:
    """Select TF-IDF/C by time-series CV using training rows only."""
    splitter = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for min_df in (3, 5, 8):
        for word_ngram in ((1, 1), (1, 2)):
            for C in (0.8, 1.2, 1.8):
                scores = []
                for fit_idx, val_idx in splitter.split(train):
                    pipe = make_pipeline(
                        LinearSVC(C=C, class_weight="balanced", random_state=RANDOM_STATE),
                        min_df=min_df,
                        word_ngram=word_ngram,
                        char_ngram=(2, 3),
                    )
                    pipe.fit(train.iloc[fit_idx]["text"], train.iloc[fit_idx]["trend_signal"])
                    pred = pipe.predict(train.iloc[val_idx]["text"])
                    scores.append(f1_score(
                        train.iloc[val_idx]["trend_signal"],
                        pred,
                        average="macro",
                        labels=LABELS,
                        zero_division=0,
                    ))
                rows.append({
                    "min_df": min_df,
                    "word_ngram": f"{word_ngram[0]}-{word_ngram[1]}",
                    "char_ngram": "2-3",
                    "C": C,
                    "cv_macro_f1": float(np.mean(scores)),
                    "cv_std": float(np.std(scores)),
                })
    tuning = pd.DataFrame(rows).sort_values(["cv_macro_f1", "cv_std"], ascending=[False, True]).reset_index(drop=True)
    best_row = tuning.iloc[0]
    best = {
        "min_df": int(best_row["min_df"]),
        "word_ngram": (1, 1) if best_row["word_ngram"] == "1-1" else (1, 2),
        "char_ngram": (2, 3),
        "C": float(best_row["C"]),
        "cv_macro_f1": float(best_row["cv_macro_f1"]),
        "cv_std": float(best_row["cv_std"]),
    }
    return best, tuning


def candidate_models(best_cfg: dict) -> dict:
    common = {
        "min_df": best_cfg["min_df"],
        "word_ngram": best_cfg["word_ngram"],
        "char_ngram": best_cfg["char_ngram"],
    }
    return {
        "LinearSVC": make_pipeline(
            LinearSVC(C=best_cfg["C"], class_weight="balanced", random_state=RANDOM_STATE),
            **common,
        ),
        "LogisticRegression": make_pipeline(
            LogisticRegression(max_iter=3000, C=1.5, class_weight="balanced", random_state=RANDOM_STATE),
            **common,
        ),
        "ComplementNB": make_pipeline(ComplementNB(alpha=0.4), **common),
    }


def train_and_compare(
    news_scored: pd.DataFrame,
) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train, test = time_split(news_scored)
    best_cfg, tuning = tune_linear_svc(train)

    results = []
    fitted = {}
    predictions = {}
    for name, pipe in candidate_models(best_cfg).items():
        pipe.fit(train["text"], train["trend_signal"])
        pred = pipe.predict(test["text"])
        fitted[name] = pipe
        predictions[name] = pred
        results.append({
            "model": name,
            "train_rows": len(train),
            "test_rows": len(test),
            "accuracy": accuracy_score(test["trend_signal"], pred),
            "macro_f1": f1_score(test["trend_signal"], pred, average="macro", labels=LABELS, zero_division=0),
            "weighted_f1": f1_score(test["trend_signal"], pred, average="weighted", labels=LABELS, zero_division=0),
            "cv_macro_f1": best_cfg["cv_macro_f1"] if name == "LinearSVC" else np.nan,
            "cv_std": best_cfg["cv_std"] if name == "LinearSVC" else np.nan,
        })
    metrics = pd.DataFrame(results).sort_values(["macro_f1", "accuracy"], ascending=False).reset_index(drop=True)
    best_name = str(metrics.iloc[0]["model"])
    best_model = fitted[best_name]
    best_pred = predictions[best_name]

    report = classification_report(
        test["trend_signal"],
        best_pred,
        labels=LABELS,
        target_names=["利空", "中性", "利好"],
        zero_division=0,
        output_dict=True,
    )
    report_rows = []
    for label, name in [(-1, "利空"), (0, "中性"), (1, "利好")]:
        item = report.get(name, report.get(str(label), {}))
        report_rows.append({
            "model": best_name,
            "class": name,
            "precision": item.get("precision", 0),
            "recall": item.get("recall", 0),
            "f1": item.get("f1-score", 0),
            "support": item.get("support", 0),
        })
    class_metrics = pd.DataFrame(report_rows)
    cm = confusion_matrix(test["trend_signal"], best_pred, labels=LABELS)
    cm_df = pd.DataFrame(cm, index=["实际利空", "实际中性", "实际利好"], columns=["预测利空", "预测中性", "预测利好"])

    pred_df = test[["news_id", "published_at", "title", "trend_signal", "sentiment_score"]].copy()
    pred_df["predicted_signal"] = best_pred
    pred_df["model"] = best_name

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "sentiment_model.joblib")
    joblib.dump({
        "best_model": best_name,
        "features": "TF-IDF word+char",
        "min_df": best_cfg["min_df"],
        "word_ngram": best_cfg["word_ngram"],
        "char_ngram": best_cfg["char_ngram"],
        "C": best_cfg["C"],
        "cv_macro_f1": best_cfg["cv_macro_f1"],
        "test_macro_f1": float(metrics.iloc[0]["macro_f1"]),
        "test_accuracy": float(metrics.iloc[0]["accuracy"]),
        "split_cutoff": str(test["published_at"].min()),
        "labels": LABELS,
    }, MODELS_DIR / "metadata.joblib")
    return best_model, metrics, class_metrics, cm_df, pred_df, tuning


def predict_signal(model: Pipeline, title: str, content: str = "") -> tuple[int, float]:
    text = f"{title}。 {content}"
    label = int(model.predict([text])[0])
    estimator = model.named_steps["model"]
    if hasattr(estimator, "predict_proba"):
        proba = model.predict_proba([text])[0]
        classes = list(estimator.classes_)
        score = float(proba[classes.index(1)] - proba[classes.index(-1)])
    elif hasattr(estimator, "decision_function"):
        raw = float(model.decision_function([text])[0])
        score = math.tanh(raw / 2.0)
    else:
        score = float(label) * 0.5
    return label, score
