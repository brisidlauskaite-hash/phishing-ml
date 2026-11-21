"""Greita duomenų rinkinio apžvalga prieš valymą (R1 pagrindas)."""
import pandas as pd

from config import DATA_RAW, LABEL_COLUMN


def main() -> None:
    df = pd.read_csv(DATA_RAW)

    print("Forma (eilutės, stulpeliai):", df.shape)
    print("\nStulpeliai ir tipai:")
    print(df.dtypes)

    print("\nTrūkstamos reikšmės:")
    print(df.isna().sum())

    if LABEL_COLUMN in df.columns:
        print("\nEtikečių pasiskirstymas:")
        print(df[LABEL_COLUMN].value_counts(dropna=False))

    print("\nPasikartojančios eilutės (visi stulpeliai):", df.duplicated().sum())

    print("\nPirmos 3 eilutės:")
    with pd.option_context("display.max_colwidth", 120, "display.width", 200):
        print(df.head(3))


if __name__ == "__main__":
    main()
