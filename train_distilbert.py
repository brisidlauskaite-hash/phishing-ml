"""DistilBERT fine-tuning for phishing email classification."""
import json
import os
import platform
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
)

from config import DATA_TEST, DATA_TRAIN, DATA_VAL, RANDOM_STATE, RESULTS_DIR

BERT_CONFIG = {
    "model_name": "distilbert-base-uncased",
    "max_length": 256,
    "batch_size": 16,
    "epochs": 3,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class EmailDataset(Dataset):
    def __init__(self, texts: list, labels: list, tokenizer, max_length: int):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def build_speed_benchmark_texts(
    test_df: pd.DataFrame, val_df: pd.DataFrame, min_samples: int = 1000
) -> list:
    combined = pd.concat([test_df["text"], val_df["text"]], ignore_index=True).tolist()
    while len(combined) < min_samples:
        combined.extend(combined)
    return combined[: max(min_samples, len(test_df) + len(val_df))]


@torch.no_grad()
def evaluate_loss(model, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        bs = batch["labels"].size(0)
        total_loss += outputs.loss.item() * bs
        total_samples += bs
    return total_loss / total_samples


@torch.no_grad()
def predict_texts(
    model,
    tokenizer,
    texts: list,
    device: torch.device,
    max_length: int,
    batch_size: int = 32,
) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        enc = tokenizer(
            chunk,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits
        preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(preds)


def main() -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    set_seed(RANDOM_STATE)
    device = get_device()
    print(f"Naudojamas irenginys: {device}")

    train_df = pd.read_csv(DATA_TRAIN)
    val_df = pd.read_csv(DATA_VAL)
    test_df = pd.read_csv(DATA_TEST)

    tokenizer = DistilBertTokenizerFast.from_pretrained(BERT_CONFIG["model_name"])
    model = DistilBertForSequenceClassification.from_pretrained(
        BERT_CONFIG["model_name"], num_labels=2
    ).to(device)

    train_ds = EmailDataset(
        train_df["text"].astype(str).tolist(),
        train_df["label"].tolist(),
        tokenizer,
        BERT_CONFIG["max_length"],
    )
    val_ds = EmailDataset(
        val_df["text"].astype(str).tolist(),
        val_df["label"].tolist(),
        tokenizer,
        BERT_CONFIG["max_length"],
    )

    train_loader = DataLoader(train_ds, batch_size=BERT_CONFIG["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BERT_CONFIG["batch_size"], shuffle=False)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=BERT_CONFIG["learning_rate"],
        weight_decay=BERT_CONFIG["weight_decay"],
    )

    loss_history = []
    t_train_start = time.perf_counter()

    for epoch in range(1, BERT_CONFIG["epochs"] + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for batch in train_loader:
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            bs = batch["labels"].size(0)
            running_loss += loss.item() * bs
            total_samples += bs

        train_loss = running_loss / total_samples
        val_loss = evaluate_loss(model, val_loader, device)
        loss_history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
            }
        )
        print(
            f"Epocha {epoch}/{BERT_CONFIG['epochs']} | "
            f"Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f}"
        )

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t_train_start

    X_test_text = test_df["text"].astype(str).tolist()
    y_test = test_df["label"].to_numpy()
    y_pred = predict_texts(
        model, tokenizer, X_test_text, device, BERT_CONFIG["max_length"]
    )
    cm = confusion_matrix(y_test, y_pred).tolist()

    bench_texts = build_speed_benchmark_texts(test_df, val_df, min_samples=1000)
    t_inf0 = time.perf_counter()
    _ = predict_texts(
        model, tokenizer, bench_texts, device, BERT_CONFIG["max_length"]
    )
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    inf_total_sec = time.perf_counter() - t_inf0
    ms_per_email = (inf_total_sec / len(bench_texts)) * 1000.0

    model_result = {
        "model": "DistilBERT",
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "confusion_matrix": cm,
        "train_time_sec": round(train_sec, 4),
        "inference_ms_per_email": round(ms_per_email, 4),
        "benchmark_sample_count": len(bench_texts),
    }

    print(
        f"\nDistilBERT | Acc: {model_result['accuracy']:.4f} | "
        f"Prec: {model_result['precision']:.4f} | Rec: {model_result['recall']:.4f} | "
        f"F1: {model_result['f1']:.4f} | Train: {model_result['train_time_sec']:.2f}s | "
        f"Inf: {model_result['inference_ms_per_email']:.4f} ms/laiskui"
    )

    output = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "device": str(device),
        },
        "random_state": RANDOM_STATE,
        "bert_config": BERT_CONFIG,
        "loss_history": loss_history,
        "model_result": model_result,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "distilbert_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("Issaugota: results/distilbert_results.json")


if __name__ == "__main__":
    main()
