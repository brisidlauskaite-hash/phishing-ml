"""DistilBERT pritaikymas (fine-tuning) phishing klasifikavimui (R3, R5, R7)."""
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import (
    BATCH_SIZE,
    DATA_TRAIN,
    DATA_VAL,
    DISTILBERT_DIR,
    DISTILBERT_NAME,
    EPOCHS,
    LEARNING_RATE,
    MAX_LENGTH,
    RANDOM_STATE,
    RESULTS_DIR,
    TRAIN_SUBSET,
)


def get_device() -> torch.device:
    """Pasirenka greičiausią prieinamą įrenginį: CUDA (Colab), MPS (Mac) arba CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Fiksuoja atsitiktinumą (R12)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(df: pd.DataFrame, tokenizer, shuffle: bool) -> DataLoader:
    """Duomenų krovėjas: tekstas tokenizuojamas ir apkarpomas kiekvienai partijai."""

    def collate(batch):
        texts, labels = zip(*batch)
        encoded = tokenizer(
            list(texts),
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([int(label) for label in labels])
        return encoded

    data = list(zip(df["text"], df["label"]))
    generator = torch.Generator().manual_seed(RANDOM_STATE) if shuffle else None
    return DataLoader(
        data,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=collate,
        generator=generator,
    )


def predict(model, loader: DataLoader, device: torch.device) -> list:
    """Grąžina prognozuojamas klases (0 / 1) visam krovėjui."""
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            batch.pop("labels")
            logits = model(**batch).logits
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())
    return predictions


def main() -> None:
    set_seed(RANDOM_STATE)
    device = get_device()
    print(f"Įrenginys: {device}")

    train = pd.read_csv(DATA_TRAIN)
    val = pd.read_csv(DATA_VAL)
    if TRAIN_SUBSET is not None:
        train = train.sample(n=TRAIN_SUBSET, random_state=RANDOM_STATE)

    tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        DISTILBERT_NAME, num_labels=2
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    train_loader = make_loader(train, tokenizer, shuffle=True)
    val_loader = make_loader(val, tokenizer, shuffle=False)

    history = []
    step_losses = []
    train_seconds = 0.0
    best_val_f1 = -1.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_losses = []
        start = time.perf_counter()
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            epoch_losses.append(loss.item())
        train_seconds += time.perf_counter() - start
        step_losses.extend(round(value, 4) for value in epoch_losses)

        val_predictions = predict(model, val_loader, device)
        val_f1 = float(f1_score(val["label"], val_predictions))
        mean_loss = float(np.mean(epoch_losses))
        history.append(
            {
                "epoch": epoch,
                "mean_loss": round(mean_loss, 4),
                "val_f1": round(val_f1, 4),
            }
        )
        print(f"Epocha {epoch}: nuostolis {mean_loss:.4f}, validavimo F1 = {val_f1:.4f}")

        # Išsaugomas geriausias pagal validavimo F1 modelis
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            DISTILBERT_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(DISTILBERT_DIR)
            tokenizer.save_pretrained(DISTILBERT_DIR)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_name": DISTILBERT_NAME,
        "device": str(device),
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "train_rows": int(len(train)),
        "train_seconds": round(train_seconds, 2),
        "best_val_f1": round(best_val_f1, 4),
        "history": history,
        "step_losses": step_losses,
    }
    with open(RESULTS_DIR / "distilbert_training.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Apmokymo laikas: {train_seconds:.1f} s")


if __name__ == "__main__":
    main()
