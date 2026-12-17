# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 24
print("Toplam deney kaydı:", len(human_df))

print("\nEksik değer sayıları:")
display(human_df.isnull().sum())

print("\nTamamen tekrar eden kayıtlar:")
print(human_df.duplicated().sum())

print("\nNesne kategorileri:")
print(sorted(human_df["category"].dropna().unique()))

print("\nKategori sayısı:")
print(human_df["category"].nunique())

print("\nDeney koşulları:")

for dataset in SELECTED_DATASETS:

    subset = human_df[
        human_df["dataset"] == dataset
    ]

    conditions = sorted(
        subset["condition"].dropna().astype(str).unique()
    )

    print(f"{dataset}: {conditions}")
