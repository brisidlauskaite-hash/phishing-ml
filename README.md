# Phishing el. laiškų aptikimas: ML ir NLP metodų palyginimas

Kursinio darbo praktinė dalis.

## Aplinka
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Pastaba: Intel Mac (x86_64) kompiuteriuose naujausia PyTorch versija su paruoštu
wheel failu yra 2.2.2 (Python 3.8–3.12), todėl versijos užfiksuotos.
GPU pagreitinimas (MPS) Intel Mac nepasiekiamas, apmokymas vyksta CPU.

## Duomenys
Nazario_5 (Champa, Rabbi, Zibran, „Phishing Email Curated Datasets“, Zenodo,
DOI 10.5281/zenodo.8339691, CC BY 4.0).
Failą įdėk į `data/raw/Nazario_5.csv`.

## Paleidimo tvarka
    python inspect_data.py          # duomenų apžvalga
    python check_source_bias.py     # kilmės (Enron) patikra
    python data_cleaning.py         # valymas (R1)
    python split.py                 # skirstymas 70/15/15 (R2)
    python train_classical.py       # klasikiniai modeliai (R3, R4)
    python evaluate.py              # metrikos ir laikas (R6, R7)
    python error_analysis.py        # klaidų analizė
    python train_distilbert.py      # DistilBERT (R5)
    python evaluate_distilbert.py   # DistilBERT vertinimas (R6, R7)
    python significance_test.py     # McNemar testas tarp modelių

Rezultatai: `results/`. Modeliai: `models/`.
