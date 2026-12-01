"""Klasikinių ML modelių apmokymas su TF-IDF požymiais (R3, R4, R7)."""
import json
import time

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import (
    DATA_TRAIN,
    DATA_VAL,
    MODELS_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    TFIDF_PARAMS,
)


def get_models() -> dict:
    """Keturi klasikiniai klasifikatoriai (visi vykdomi viena gija, kad laikas būtų palyginamas)."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "linear_svm": LinearSVC(random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE
        ),
        "naive_bayes": MultinomialNB(),
    }


def main() -> None:
    train = pd.read_csv(DATA_TRAIN)
    val = pd.read_csv(DATA_VAL)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    for name, classifier in get_models().items():
        # TF-IDF mokosi tik iš mokymo dalies (Pipeline), kad testavimo duomenys nepatektų į mokymą
        pipeline = Pipeline(
            [("tfidf", TfidfVectorizer(**TFIDF_PARAMS)), ("clf", classifier)]
        )

        start = time.perf_counter()
        pipeline.fit(train["text"], train["label"])
        train_seconds = time.perf_counter() - start

        val_f1 = f1_score(val["label"], pipeline.predict(val["text"]))
        joblib.dump(pipeline, MODELS_DIR / f"{name}.joblib")

        results[name] = {
            "train_seconds": round(train_seconds, 2),
            "val_f1": round(float(val_f1), 4),
        }
        print(f"{name}: apmokymas {train_seconds:.2f} s, validavimo F1 = {val_f1:.4f}")

    with open(RESULTS_DIR / "classical_training.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
