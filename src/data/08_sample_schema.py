# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 16
sample_file = sorted(
    (RAW_DATA_DIR / "contrast").glob("*.csv")
)[0]

sample_df = pd.read_csv(sample_file)

print("Dosya adı:", sample_file.name)
print("Veri boyutu:", sample_df.shape)

print("\nSütun isimleri:")
print(sample_df.columns.tolist())

print("\nİlk 10 deney kaydı:")
display(sample_df.head(10))

print("\nVeri tipleri:")
display(sample_df.dtypes)

print("\nEksik değer sayıları:")
display(sample_df.isnull().sum())
