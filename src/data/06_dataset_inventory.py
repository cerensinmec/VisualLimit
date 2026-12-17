# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 12
dataset_summary = []

for folder in sorted(RAW_DATA_DIR.iterdir()):
    if folder.is_dir():
        files = list(folder.glob("*.csv"))

        if files:
            dataset_summary.append({
                "Deney Türü": folder.name,
                "CSV Dosya Sayısı": len(files)
            })

dataset_summary_df = pd.DataFrame(dataset_summary)

print("Toplam deney türü:", len(dataset_summary_df))
print("Toplam CSV:", dataset_summary_df["CSV Dosya Sayısı"].sum())

display(dataset_summary_df)
