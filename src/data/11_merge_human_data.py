# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 22
human_dataframes = []

for dataset in SELECTED_DATASETS:

    folder = RAW_DATA_DIR / dataset
    files = sorted(folder.glob("*.csv"))

    for file in files:

        df = pd.read_csv(file)

        df["dataset"] = dataset
        df["source_file"] = file.name

        human_dataframes.append(df)

human_df = pd.concat(
    human_dataframes,
    ignore_index=True
)

print("Birleştirilmiş veri boyutu:", human_df.shape)

print("\nDeney türlerine göre kayıt sayısı:")

display(human_df["dataset"].value_counts())

print("\nİlk 5 kayıt:")

display(human_df.head())
