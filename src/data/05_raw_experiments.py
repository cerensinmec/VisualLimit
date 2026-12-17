# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 10
RAW_DATA_DIR = REPO_DIR / "raw-data"

if RAW_DATA_DIR.exists():
    csv_files = sorted(RAW_DATA_DIR.rglob("*.csv"))

    print("Toplam CSV dosyası:", len(csv_files))
    print("\nİlk 30 CSV dosyası:\n")

    for file in csv_files[:30]:
        print(file.relative_to(RAW_DATA_DIR))
else:
    print("raw-data klasörü bulunamadı.")
