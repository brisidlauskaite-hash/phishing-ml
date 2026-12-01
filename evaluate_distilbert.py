"""DistilBERT vertinimas testavimo dalyje: metrikos ir klasifikavimo laikas (R6, R7)."""
import json
import time

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import DATA_TEST, DISTILBERT_DIR, RESULTS_DIR, TIMING_REPEATS
from evaluate import compute_metrics
from train_distilbert import get_device, make_loader, predict


def synchronize(device: torch.device) -> None:
    """Palaukia, kol įrenginys baigs skaičiavimus (tikslesniam laiko matavimui)."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def measure_inference_ms(model, loader, device, repeats: int, n_emails: int) -> float:
    """Vidutinis klasifikavimo laikas vienam laiškui (ms), įskaitant tokenizavimą."""
    predict(model, loader, device)  # apšilimas, į laiką neįskaičiuojamas
    synchronize(device)
    start = time.perf_counter()
    for _ in range(repeats):
        predict(model, loader, device)
    synchronize(device)
    elapsed = time.perf_counter() - start
    return elapsed / (n_emails * repeats) * 1000


def main() -> None:
    test = pd.read_csv(DATA_TEST)
    with open(RESULTS_DIR / "distilbert_training.json", encoding="utf-8") as f:
        training = json.load(f)

    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_DIR).to(device)
    loader = make_loader(test, tokenizer, shuffle=False)

    predictions = predict(model, loader, device)

    row = {"model": "distilbert"}
    row.update(compute_metrics(test["label"], predictions))
    row["train_seconds"] = training["train_seconds"]
    row["ms_per_email"] = round(
        measure_inference_ms(model, loader, device, TIMING_REPEATS, len(test)), 3
    )

    pd.DataFrame(
        {"id": test["id"], "label": test["label"], "distilbert": predictions}
    ).to_csv(RESULTS_DIR / "predictions_distilbert.csv", index=False)

    results = pd.DataFrame([row])
    results.to_csv(RESULTS_DIR / "distilbert_results.csv", index=False)

    print(results.to_string(index=False))
    print(
        f"\nĮrenginys: {device}. Laikas matuotas {len(test) * TIMING_REPEATS} "
        f"klasifikavimų ({len(test)} laiškų x {TIMING_REPEATS} kartai)."
    )


if __name__ == "__main__":
    main()
