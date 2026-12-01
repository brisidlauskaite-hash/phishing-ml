"""Bendra visų modelių palyginimo lentelė (R6, R7)."""
import pandas as pd

from config import RESULTS_DIR


def main() -> None:
    classical = pd.read_csv(RESULTS_DIR / "classical_results.csv")
    distilbert = pd.read_csv(RESULTS_DIR / "distilbert_results.csv")

    results = pd.concat([classical, distilbert], ignore_index=True)
    results["errors"] = results["fp"] + results["fn"]
    results = results.sort_values(["f1", "errors"], ascending=[False, True])

    columns = [
        "model", "accuracy", "precision", "recall", "f1",
        "fp", "fn", "errors", "train_seconds", "ms_per_email",
    ]
    results = results[columns]
    results.to_csv(RESULTS_DIR / "comparison.csv", index=False)

    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
