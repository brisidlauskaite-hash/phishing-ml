"""McNemar tikslusis testas: ar skirtumai tarp modelių statistiškai reikšmingi (R6, ribotumai)."""
import itertools

import pandas as pd
from scipy.stats import binomtest

from config import RESULTS_DIR

ALPHA = 0.05


def load_predictions() -> pd.DataFrame:
    """Sujungia visų modelių prognozes pagal laiško id."""
    files = sorted(RESULTS_DIR.glob("predictions_*.csv"))
    merged = pd.read_csv(files[0])
    for path in files[1:]:
        merged = merged.merge(pd.read_csv(path), on=["id", "label"])
    return merged


def main() -> None:
    predictions = load_predictions()
    models = [c for c in predictions.columns if c not in ("id", "label")]
    correct = {m: predictions[m] == predictions["label"] for m in models}

    pairs = list(itertools.combinations(models, 2))
    rows = []
    for a, b in pairs:
        only_a = int((correct[a] & ~correct[b]).sum())  # A teisingas, B klysta
        only_b = int((~correct[a] & correct[b]).sum())  # B teisingas, A klysta
        discordant = only_a + only_b
        p_value = (
            1.0
            if discordant == 0
            else binomtest(min(only_a, only_b), discordant, 0.5).pvalue
        )
        rows.append(
            {
                "model_a": a,
                "model_b": b,
                "only_a_correct": only_a,
                "only_b_correct": only_b,
                "p_value": round(float(p_value), 4),
                "p_bonferroni": round(float(min(1.0, p_value * len(pairs))), 4),
            }
        )

    results = pd.DataFrame(rows)
    results["significant_0.05"] = results["p_bonferroni"] < ALPHA
    results.to_csv(RESULTS_DIR / "significance_results.csv", index=False)

    print(results.to_string(index=False))
    print(
        f"\nPorų: {len(pairs)}. p_bonferroni pakoreguotas dėl kelių palyginimų; "
        f"reikšmingu laikoma p_bonferroni < {ALPHA}."
    )


if __name__ == "__main__":
    main()
