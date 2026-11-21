"""Klasikiniai ML modeliai su TF-IDF požymiais (R3, R4, R6, R7)."""
import json
import platform
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from config import DATA_TEST, DATA_TRAIN, DATA_VAL, RANDOM_STATE, RESULTS_DIR

# Dokumentuoti TF-IDF parametrai (R3)
TFIDF_PARAMS = {
    "max_features": 10_000,
    "ngram_range": (1, 2),
    "sublinear_tf": True,
    "lowercase": True,
}


def build_speed_benchmark_texts(test_df: pd.DataFrame, val_df: pd.DataFrame, min_samples: int = 1000) -> list[str]:
    """Paruošia bent 1 000 laiškų imtį klasifikavimo greičio matavimui (R7)."""
    combined = pd.concat([test_df["text"], val_df["text"]], ignore_index=True).tolist()
    while len(combined) < min_samples:
        combined.extend(combined)
    return combined[:max(min_samples, len(test_df) + len(val_df))]


def get_models() -> dict:
    """Keturi klasikiniai modeliai su užfiksuotu seed (R4, R12)."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Linear SVM": LinearSVC(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Naive Bayes": MultinomialNB(),
    }


def main() -> None:
    train_df = pd.read_csv(DATA_TRAIN)
    val_df = pd.read_csv(DATA_VAL)
    test_df = pd.read_csv(DATA_TEST)

    X_train_text = train_df["text"].astype(str).tolist()
    y_train = train_df["label"].to_numpy()

    X_test_text = test_df["text"].astype(str).tolist()
    y_test = test_df["label"].to_numpy()

    bench_texts = build_speed_benchmark_texts(test_df, val_df, min_samples=1000)

    # 1. TF-IDF požymių išgavimas (R3)
    t_vec_start = time.perf_counter()
    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    X_train = vectorizer.fit_transform(X_train_text)
    vec_fit_sec = time.perf_counter() - t_vec_start

    X_test = vectorizer.transform(X_test_text)

    results = []
    for name, model in get_models().items():
        # 2. Apmokymo laikas (įskaitant TF-IDF transformaciją)
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_sec = (time.perf_counter() - t0) + vec_fit_sec

        # 3. Vertinimas testavimo dalyje (R6)
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred).tolist()

        # 4. Klasifikavimo greitis vienam laiškui (ms) ant >= 1 000 laiškų (R7)
        t_inf0 = time.perf_counter()
        X_bench = vectorizer.transform(bench_texts)
        _ = model.predict(X_bench)
        inf_total_sec = time.perf_counter() - t_inf0
        ms_per_email = (inf_total_sec / len(bench_texts)) * 1000.0

        row = {
            "model": name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "f1": round(float(f1_score(y_test, y_pred)), 4),
            "confusion_matrix": cm,
            "train_time_sec": round(train_sec, 4),
            "inference_ms_per_email": round(ms_per_email, 4),
            "benchmark_sample_count": len(bench_texts),
        }
        results.append(row)
        print(
            f"{name:22s} | Acc: {row['accuracy']:.4f} | Prec: {row['precision']:.4f} | "
            f"Rec: {row['recall']:.4f} | F1: {row['f1']:.4f} | "
            f"Train: {row['train_time_sec']:.3f}s | Inf: {row['inference_ms_per_email']:.4f} ms/laiškui"
        )

    output = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "device": "CPU",
        },
        "random_state": RANDOM_STATE,
        "tfidf_params": {
            **TFIDF_PARAMS,
            "ngram_range": list(TFIDF_PARAMS["ngram_range"]),
            "vocab_size": int(len(vectorizer.vocabulary_)),
        },
        "models": results,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "classical_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("\nIšsaugota: results/classical_results.json")


if __name__ == "__main__":
    main()
