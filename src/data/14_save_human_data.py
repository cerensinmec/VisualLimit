# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 28
output_path = (
    PROJECT_DIR
    / "data"
    / "human_responses"
    / "human_experiments_combined.csv"
)

human_df.to_csv(output_path, index=False)

print("Veri başarıyla kaydedildi.")
print("Dosya konumu:", output_path)

print(
    f"Dosya boyutu: "
    f"{output_path.stat().st_size / 1024**2:.2f} MB"
)
