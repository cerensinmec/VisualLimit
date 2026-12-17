# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 20
SELECTED_DATASETS = [
    "contrast",
    "low-pass",
    "high-pass",
    "uniform-noise",
    "phase-scrambling",
    "power-equalisation"
]

for dataset in SELECTED_DATASETS:
    files = list(
        (RAW_DATA_DIR / dataset).glob("*.csv")
    )

    print(f"{dataset}: {len(files)} CSV")
