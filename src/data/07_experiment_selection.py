# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 14
from pathlib import Path

PROJECT_DIR = Path(str(__import__("os").environ.get("VISUALLIMIT_PROJECT_DIR", "/content/drive/MyDrive/VisualLimit")))
RAW_DATA_DIR = PROJECT_DIR / "references" / "model-vs-human" / "raw-data"
SELECTED_DATASETS = [
    "contrast",
    "low-pass",
    "high-pass",
    "uniform-noise",
    "phase-scrambling",
    "power-equalisation"
]

print("VisualLimit - Veri Seti Uygunluk Kontrolü")
print("-" * 50)

for dataset in SELECTED_DATASETS:
    path = RAW_DATA_DIR / dataset

    if path.exists():
        files = list(path.glob("*.csv"))
        print(f"✓ {dataset}: {len(files)} CSV dosyası")
    else:
        print(f"✗ {dataset}: Bulunamadı")
