"""Duomenų valymas (R1): tekstas, dublikatai, tušti įrašai, etiketės."""
import html
import json
import re

import pandas as pd

from config import (
    DATA_CLEAN,
    DATA_RAW,
    LABEL_COLUMN,
    LABEL_MAP,
    MAX_TEXT_CHARS,
    MIN_TEXT_CHARS,
    RESULTS_DIR,
    TEXT_COLUMNS,
)

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


def build_text(df: pd.DataFrame) -> pd.Series:
    """Sujungia pasirinktus stulpelius (pvz., subject + body) į vieną tekstą."""
    parts = [df[col].fillna("").astype(str) for col in TEXT_COLUMNS]
    return parts[0].str.cat(parts[1:], sep=" ") if len(parts) > 1 else parts[0]


def clean_text(text: str) -> str:
    """Pašalina HTML žymes ir objektus, sutvarko tarpus."""
    text = html.unescape(text)
    text = TAG_RE.sub(" ", text)
    return WS_RE.sub(" ", text).strip()


def normalize_labels(series: pd.Series) -> pd.Series:
    """Paverčia etiketes į 0 / 1 pagal LABEL_MAP."""
    mapped = series.astype(str).str.strip().str.lower().map(LABEL_MAP)
    if mapped.isna().any():
        unknown = sorted(series[mapped.isna()].astype(str).unique())
        raise ValueError(f"Nežinomos etiketės: {unknown}. Papildyk LABEL_MAP.")
    return mapped.astype(int)


def main() -> None:
    df = pd.read_csv(DATA_RAW)
    summary = {"raw_rows": int(len(df))}

    out = pd.DataFrame(
        {
            "text": build_text(df).map(clean_text),
            "label": normalize_labels(df[LABEL_COLUMN]),
        }
    )

    # 0) per ilgi tekstai apkarpomi (pvz., užkoduoti priedai)
    if MAX_TEXT_CHARS is not None:
        too_long = out["text"].str.len() > MAX_TEXT_CHARS
        summary["truncated_texts"] = int(too_long.sum())
        out["text"] = out["text"].str.slice(0, MAX_TEXT_CHARS)

    # 1) tušti ir per trumpi tekstai
    too_short = out["text"].str.len() < MIN_TEXT_CHARS
    summary["removed_empty_or_short"] = int(too_short.sum())
    out = out[~too_short]

    # 2) prieštaringos etiketės: tas pats tekstas su skirtingomis etiketėmis
    label_count = out.groupby("text")["label"].transform("nunique")
    conflicting = label_count > 1
    summary["removed_conflicting_labels"] = int(conflicting.sum())
    out = out[~conflicting]

    # 3) tikri dublikatai (tas pats tekstas ir ta pati etiketė)
    dup = out.duplicated(subset="text", keep="first")
    summary["removed_duplicates"] = int(dup.sum())
    out = out[~dup]

    out = out.reset_index(drop=True)
    summary["clean_rows"] = int(len(out))
    summary["label_counts"] = {
        str(k): int(v) for k, v in out["label"].value_counts().items()
    }

    DATA_CLEAN.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(DATA_CLEAN, index=False)
    with open(RESULTS_DIR / "cleaning_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
