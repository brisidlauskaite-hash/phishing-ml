"""Vienas stratifikuotas skirstymas į mokymo, validavimo ir testavimo dalis (R2)."""
import json

import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    DATA_CLEAN,
    DATA_TEST,
    DATA_TRAIN,
    DATA_VAL,
    RANDOM_STATE,
    RESULTS_DIR,
    TEST_SIZE,
    VAL_SIZE,
)


def describe(part: pd.DataFrame) -> dict:
    """Dalies dydis ir klasių pasiskirstymas."""
    counts = part["label"].value_counts().sort_index()
    return {
        "rows": int(len(part)),
        "label_counts": {str(k): int(v) for k, v in counts.items()},
        "phishing_share": round(float((part["label"] == 1).mean()), 4),
    }


def main() -> None:
    df = pd.read_csv(DATA_CLEAN)
    df.insert(0, "id", df.index)

    train_val, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df["label"],
        random_state=RANDOM_STATE,
    )
    train, val = train_test_split(
        train_val,
        test_size=VAL_SIZE / (1 - TEST_SIZE),
        stratify=train_val["label"],
        random_state=RANDOM_STATE,
    )

    # Patikra: dalys nesikerta
    ids = [set(part["id"]) for part in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert sum(len(i) for i in ids) == len(df)

    for part, path in ((train, DATA_TRAIN), (val, DATA_VAL), (test, DATA_TEST)):
        part.reset_index(drop=True).to_csv(path, index=False)

    summary = {
        "random_state": RANDOM_STATE,
        "stratified_by": "label",
        "train": describe(train),
        "val": describe(val),
        "test": describe(test),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
