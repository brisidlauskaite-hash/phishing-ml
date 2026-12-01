"""Modelių vertinimas testavimo dalyje: metrikos ir klasifikavimo laikas (R6, R7)."""
import json
import time

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import DATA_TEST, MODELS_DIR, RESULTS_DIR, TIMING_REPEATS


def compute_metrics(y_true, y_pred) -> dict:
    """Metrikos phishing klasei (1) ir klaidų matrica."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def measure_inference_ms(model, texts, repeats: int) -> float:
    """Vidutinis klasifikavimo laikas vienam laiškui (ms)."""
    model.predict(texts)  # apšilimas, į laiką neįskaičiuojamas
    start = time.perf_counter()
    for _ in range(repeats):
        model.predict(texts)
    elapsed = time.perf_counter() - start
    return elapsed / (len(texts) * repeats) * 1000


def main() -> None:
    test = pd.read_csv(DATA_TEST)
    with open(RESULTS_DIR / "classical_training.json", encoding="utf-8") as f:
        training = json.load(f)

    rows = []
    all_predictions = {}
    for name, info in training.items():
        model = joblib.load(MODELS_DIR / f"{name}.joblib")
        predictions = model.predict(test["text"])
        all_predictions[name] = predictions

        row = {"model": name}
        row.update(compute_metrics(test["label"], predictions))
        row["train_seconds"] = info["train_seconds"]
        row["ms_per_email"] = round(
            measure_inference_ms(model, test["text"], TIMING_REPEATS), 3
        )
        rows.append(row)

    # Prognozės išsaugomos reikšmingumo testui (significance_test.py)
    pd.DataFrame(
        {"id": test["id"], "label": test["label"], **all_predictions}
    ).to_csv(RESULTS_DIR / "predictions_classical.csv", index=False)

    results = pd.DataFrame(rows).sort_values("f1", ascending=False)
    results.to_csv(RESULTS_DIR / "classical_results.csv", index=False)

    print(results.to_string(index=False))
    print(
        f"\nLaikas matuotas {len(test) * TIMING_REPEATS} klasifikavimų "
        f"({len(test)} laiškų x {TIMING_REPEATS} kartai)."
    )


if __name__ == "__main__":
    main()
