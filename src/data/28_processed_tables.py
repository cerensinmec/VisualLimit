# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 57
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

processed_tables = {
    "human_trials.csv": human_trials_df,
    "image_metadata.csv": image_metadata_df,
    "matched_experiments.csv": matched_experiments_df,
    "human_image_performance.csv": human_image_performance_df,
    "data_quality_report.csv": data_quality_report_df
}

saved_files = []

for filename, frame in processed_tables.items():

    file_path = PROCESSED_DIR / filename
    temp_path = file_path.with_suffix(".tmp")

    # Güvenli dosya kaydı
    frame.to_csv(
        temp_path,
        index=False,
        encoding="utf-8"
    )

    temp_path.replace(file_path)

    # Kaydedilen dosyanın doğrulanması
    saved_df = pd.read_csv(
        file_path,
        dtype={"condition_normalized": str}
    )

    if saved_df.shape != frame.shape:
        raise ValueError(
            f"Dosya doğrulaması başarısız: {filename}"
        )

    saved_files.append({
        "file": filename,
        "rows": frame.shape[0],
        "columns": frame.shape[1],
        "size_mb": round(
            file_path.stat().st_size / (1024 ** 2), 3
        ),
        "status": "Verified"
    })


saved_files_df = pd.DataFrame(saved_files)

print("VISUALLIMIT — Veri Hazırlama Tamamlandı")
print("=" * 60)

display(saved_files_df)

print("\nKaydedilen dosya sayısı:", len(saved_files))
print(
    "Toplam dosya boyutu:",
    round(saved_files_df["size_mb"].sum(), 3),
    "MB"
)

print("\nKayıt konumu:", PROCESSED_DIR)

print("\nBAŞARILI: Tüm analiz tabloları kaydedildi.")
