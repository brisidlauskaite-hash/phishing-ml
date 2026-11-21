# Phishing el. laiškų aptikimo ML ir NLP metodų palyginimas

## Aplinkos paruošimas ir paleidimas

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements_lock.txt

python inspect_data.py
python check_source_bias.py
python data_cleaning.py
python split.py
python train_classical.py
python train_distilbert.py
python summarize_and_plot.py

Pastaba: `data/raw/Nazario_5.csv` į repozitoriją neįkeltas; jį reikia padėti į `data/raw/Nazario_5.csv`.
