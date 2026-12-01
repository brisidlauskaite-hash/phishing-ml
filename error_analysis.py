"""Klaidų analizė testavimo dalyje: kuriuos laiškus modeliai klasifikuoja neteisingai (R6, ribotumai)."""
import itertools
import json

import joblib
import pandas as pd

from config import DATA_TEST, MODELS_DIR, RESULTS_DIR

SNIPPET_CHARS = 150


def main() -> None:
    test = pd.read_csv(DATA_TEST)
    with open(RESULTS_DIR / "classical_training.json", encoding="utf-8") as f:
        names = list(json.load(f))

    errors = {}
    for name in names:
        model = joblib.load(MODELS_DIR / f"{name}.joblib")
        wrong = test[model.predict(test["text"]) != test["label"]]
        errors[name] = set(wrong["id"])

        print(f"\n{name}: {len(wrong)} klaidų")
        for _, row in wrong.iterrows():
            kind = "FP (teisėtas pažymėtas kaip phishing)" if row["label"] == 0 else "FN (phishing nepastebėtas)"
            snippet = " ".join(str(row["text"])[:SNIPPET_CHARS].split())
            print(f"  id={row['id']} {kind}: {snippet}")

    print("\nKlaidų sutapimas tarp modelių:")
    for a, b in itertools.combinations(names, 2):
        print(f"  {a} ir {b}: bendrų klaidų {len(errors[a] & errors[b])}")
    print("Klaidos, kurias daro visi modeliai:", sorted(set.intersection(*errors.values())))


if __name__ == "__main__":
    main()
