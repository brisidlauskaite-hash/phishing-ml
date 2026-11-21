"""Patikra, ar etiketę lemia laiško kilmė (pvz., Enron), o ne phishing požymiai."""
import pandas as pd

from config import DATA_RAW, LABEL_COLUMN, TEXT_COLUMNS

KEYWORD = "enron"


def main() -> None:
    df = pd.read_csv(DATA_RAW)

    text = df[TEXT_COLUMNS].fillna("").astype(str).agg(" ".join, axis=1)
    df["text_len"] = text.str.len()
    df["sender_has_keyword"] = (
        df["sender"].fillna("").str.lower().str.contains(KEYWORD)
    )
    df["text_has_keyword"] = text.str.lower().str.contains(KEYWORD)

    print(f"Laiškai, kurių siuntėjas turi „{KEYWORD}“, pagal etiketę:")
    print(df.groupby(LABEL_COLUMN)["sender_has_keyword"].agg(["sum", "count"]))

    print(f"\nLaiškai, kurių tekste (subject + body) yra „{KEYWORD}“, pagal etiketę:")
    print(df.groupby(LABEL_COLUMN)["text_has_keyword"].agg(["sum", "count"]))

    print("\nTeksto ilgis (simboliai) pagal etiketę:")
    print(df.groupby(LABEL_COLUMN)["text_len"].describe()[["mean", "50%", "max"]])


if __name__ == "__main__":
    main()
