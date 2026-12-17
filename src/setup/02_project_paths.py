# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 4
from pathlib import Path

PROJECT_DIR = Path(str(__import__("os").environ.get("VISUALLIMIT_PROJECT_DIR", "/content/drive/MyDrive/VisualLimit")))

folders = [
    "data/raw",
    "data/processed",
    "data/human_responses",
    "notebooks",
    "models",
    "src",
    "results/graphs",
    "results/tables",
    "results/experiments",
    "references",
    "demo",
    "reports"
]

for folder in folders:
    path = PROJECT_DIR / folder
    path.mkdir(parents=True, exist_ok=True)
    print(f"Oluşturuldu: {folder}")

print("\nVisualLimit proje klasörleri hazır!")
