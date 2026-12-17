# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 59
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from scipy import stats
from IPython.display import display


# 1. EDA çıktı klasörleri
EDA_DIR = PROJECT_DIR / "results" / "eda"

EDA_FIGURES_DIR = EDA_DIR / "figures"
EDA_TABLES_DIR = EDA_DIR / "tables"

for directory in [EDA_FIGURES_DIR, EDA_TABLES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# 2. Veri seti isimleri
DATASET_LABELS = {
    "contrast": "Contrast",
    "low-pass": "Low-pass",
    "high-pass": "High-pass",
    "uniform-noise": "Uniform Noise",
    "phase-scrambling": "Phase Scrambling",
    "power-equalisation": "Power Equalisation"
}

DATASET_ORDER = list(DATASET_LABELS.keys())


# 3. Ortak renk paleti
DATASET_COLORS = dict(zip(
    DATASET_ORDER,
    [
        "#2563EB",
        "#0D9488",
        "#7C3AED",
        "#EA580C",
        "#DB2777",
        "#64748B"
    ]
))

HUMAN_COLOR = "#2563EB"

MODEL_COLORS = {
    "ResNet50": "#EA580C",
    "EfficientNet-B0": "#0D9488",
    "ViT-B/16": "#7C3AED"
}


# 4. Akademik grafik tasarımı
sns.set_theme(
    style="whitegrid",
    context="notebook",
    font="DejaVu Sans"
)

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.18,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "legend.frameon": False
})

# %% Original notebook cell 60
# 5. Ortak grafik kaydetme fonksiyonu
def save_figure(fig, filename):

    fig.tight_layout()

    for extension in ["png", "svg"]:

        fig.savefig(
            EDA_FIGURES_DIR / f"{filename}.{extension}",
            bbox_inches="tight",
            facecolor="white"
        )

    plt.show()
    plt.close(fig)


# 6. Ortak tablo kaydetme fonksiyonu
def save_table(frame, filename):

    frame.to_csv(
        EDA_TABLES_DIR / f"{filename}.csv",
        index=False,
        encoding="utf-8"
    )


# 7. Analiz tablolarının kontrolü
eda_tables = {
    "Human Trials": human_trials_df,
    "Image Metadata": image_metadata_df,
    "Matched Experiments": matched_experiments_df,
    "Human Image Performance": human_image_performance_df,
    "Data Quality Report": data_quality_report_df
}

eda_overview_df = pd.DataFrame([
    {
        "table": name,
        "rows": frame.shape[0],
        "columns": frame.shape[1],
        "missing_values": int(frame.isna().sum().sum()),
        "memory_mb": round(
            frame.memory_usage(deep=True).sum() / 1024**2,
            2
        )
    }
    for name, frame in eda_tables.items()
])


# 8. Ortam hazırlık raporu
print("VISUALLIMIT — EDA Ortamı")
print("=" * 60)

print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Seaborn:", sns.__version__)

print("\nAnalize hazır tablolar:")
display(eda_overview_df)

print("\nGrafik klasörü:", EDA_FIGURES_DIR)
print("Tablo klasörü:", EDA_TABLES_DIR)

save_table(eda_overview_df, "00_eda_overview")

print("\nBAŞARILI: EDA ortamı hazır.")
