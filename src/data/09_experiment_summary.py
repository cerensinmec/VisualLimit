# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 18
experiment_summary = []

for dataset in SELECTED_DATASETS:
    folder = RAW_DATA_DIR / dataset

    if not folder.exists():
        continue

    files = sorted(folder.glob("*.csv"))
    total_trials = 0

    for file in files:
        df = pd.read_csv(file)
        total_trials += len(df)

    experiment_summary.append({
        "Deney Türü": dataset,
        "CSV Sayısı": len(files),
        "Deney Kaydı Sayısı": total_trials
    })

experiment_summary_df = pd.DataFrame(experiment_summary)

display(experiment_summary_df)

print(
    "\nToplam insan deney kaydı:",
    experiment_summary_df["Deney Kaydı Sayısı"].sum()
)
