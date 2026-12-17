# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 62
# 1. Veri seti dağılımı
dataset_distribution_df = pd.DataFrame({
    "human_trials": human_trials_df.groupby("dataset").size(),
    "model_images": image_metadata_df.groupby("dataset").size(),
    "categories": image_metadata_df.groupby("dataset")["category"].nunique(),
    "conditions": image_metadata_df.groupby("dataset")["condition_normalized"].nunique()
}).reindex(DATASET_ORDER)

dataset_distribution_df["human_trials_per_image"] = (
    dataset_distribution_df["human_trials"]
    / dataset_distribution_df["model_images"]
)

dataset_distribution_df["human_share_pct"] = (
    dataset_distribution_df["human_trials"]
    / len(human_trials_df) * 100
)

dataset_distribution_df["image_share_pct"] = (
    dataset_distribution_df["model_images"]
    / len(image_metadata_df) * 100
)

dataset_distribution_df = dataset_distribution_df.reset_index()

print("1. VERİ SETİ DAĞILIMI")
display(dataset_distribution_df)

save_table(dataset_distribution_df, "01_dataset_distribution")


# Grafik 1 — Veri seti büyüklükleri
fig, ax = plt.subplots(figsize=(13, 6))

x = np.arange(len(DATASET_ORDER))
width = 0.35

bars_human = ax.bar(
    x - width / 2,
    dataset_distribution_df["human_trials"],
    width,
    label="Human Trials",
    color=HUMAN_COLOR
)

bars_model = ax.bar(
    x + width / 2,
    dataset_distribution_df["model_images"],
    width,
    label="Model Images",
    color="#94A3B8"
)

ax.bar_label(bars_human, padding=4)
ax.bar_label(bars_model, padding=4)

ax.set_xticks(x)
ax.set_xticklabels(
    [DATASET_LABELS[d] for d in DATASET_ORDER],
    rotation=15
)

ax.set_title("Dataset Distribution")
ax.set_ylabel("Number of Records")
ax.set_ylim(0, dataset_distribution_df["human_trials"].max() * 1.18)
ax.legend()

save_figure(fig, "01_dataset_distribution")

# %% Original notebook cell 63
# 2. Nesne kategorilerinin dağılımı
category_distribution_df = pd.DataFrame({
    "human_trials": human_trials_df.groupby("category").size(),
    "model_images": image_metadata_df.groupby("category").size()
}).sort_values("human_trials", ascending=False)

category_distribution_df["human_share_pct"] = (
    category_distribution_df["human_trials"]
    / len(human_trials_df) * 100
)

category_distribution_df["image_share_pct"] = (
    category_distribution_df["model_images"]
    / len(image_metadata_df) * 100
)

category_distribution_df = category_distribution_df.reset_index()

print("\n2. NESNE KATEGORİLERİNİN DAĞILIMI")
display(category_distribution_df)

save_table(category_distribution_df, "02_category_distribution")


# Grafik 2 — Kategori dağılımı
fig, ax = plt.subplots(figsize=(11, 8))

bars = ax.barh(
    category_distribution_df["category"],
    category_distribution_df["human_trials"],
    color=HUMAN_COLOR
)

ax.bar_label(bars, padding=5)
ax.invert_yaxis()

ax.set_title("Object Category Distribution")
ax.set_xlabel("Number of Human Trials")
ax.set_ylabel("Object Category")
ax.set_xlim(
    0,
    category_distribution_df["human_trials"].max() * 1.18
)

save_figure(fig, "02_category_distribution")


# 3. Veri seti ve kategori ilişkisi
dataset_category_matrix = pd.crosstab(
    human_trials_df["category"],
    human_trials_df["dataset"]
).reindex(columns=DATASET_ORDER, fill_value=0)

save_table(
    dataset_category_matrix.reset_index(),
    "03_dataset_category_matrix"
)


# Grafik 3 — Kategori dengesi ısı haritası
fig, ax = plt.subplots(figsize=(12, 9))

sns.heatmap(
    dataset_category_matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    linewidths=0.5,
    cbar_kws={"label": "Human Trials"},
    ax=ax
)

ax.set_xticklabels(
    [DATASET_LABELS[d] for d in DATASET_ORDER],
    rotation=20,
    ha="right"
)

ax.set_title("Category Distribution Across Datasets")
ax.set_xlabel("Dataset")
ax.set_ylabel("Object Category")

save_figure(fig, "03_dataset_category_heatmap")

# %% Original notebook cell 64
# 4. Deney koşullarının dağılımı
condition_distribution_df = (
    human_trials_df
    .groupby(["dataset", "condition_normalized"])
    .size()
    .rename("human_trials")
    .reset_index()
    .merge(
        image_metadata_df
        .groupby(["dataset", "condition_normalized"])
        .size()
        .rename("model_images")
        .reset_index(),
        on=["dataset", "condition_normalized"],
        how="outer",
        validate="one_to_one"
    )
)

condition_distribution_df["human_trials_per_image"] = (
    condition_distribution_df["human_trials"]
    / condition_distribution_df["model_images"]
)

print("\n3. DENEY KOŞULLARININ DAĞILIMI")
display(condition_distribution_df)

save_table(
    condition_distribution_df,
    "04_condition_distribution"
)


# Grafik 4 — Altı veri setinin deney koşulları
fig, axes = plt.subplots(2, 3, figsize=(19, 10))

for ax, dataset in zip(axes.flat, DATASET_ORDER):

    subset = condition_distribution_df.loc[
        condition_distribution_df["dataset"] == dataset
    ]

    bars = ax.bar(
        subset["condition_normalized"].astype(str),
        subset["human_trials"],
        color=DATASET_COLORS[dataset]
    )

    ax.bar_label(bars, padding=3, fontsize=9)

    ax.set_title(DATASET_LABELS[dataset])
    ax.set_xlabel("Experimental Condition")
    ax.set_ylabel("Human Trials")
    ax.tick_params(axis="x", rotation=35)

    ax.set_ylim(
        0,
        subset["human_trials"].max() * 1.2
    )

fig.suptitle(
    "Experimental Condition Distribution",
    fontsize=18,
    fontweight="bold"
)

save_figure(fig, "04_condition_distribution")


# 5. Görüntü başına insan yanıtı dağılımı
trial_frequency_df = (
    human_image_performance_df["human_trials"]
    .value_counts()
    .sort_index()
    .rename_axis("trials_per_image")
    .reset_index(name="image_count")
)

trial_frequency_df["percentage"] = (
    trial_frequency_df["image_count"]
    / len(image_metadata_df) * 100
)

print("\n4. GÖRÜNTÜ BAŞINA İNSAN YANITI")
display(trial_frequency_df)

save_table(
    trial_frequency_df,
    "05_trials_per_image"
)


# Grafik 5 — Deney tasarımı tutarlılığı
fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    trial_frequency_df["trials_per_image"].astype(str),
    trial_frequency_df["image_count"],
    color="#0D9488",
    width=0.4
)

ax.bar_label(bars, padding=5)

ax.set_title("Human Trials per Image")
ax.set_xlabel("Number of Human Trials")
ax.set_ylabel("Number of Images")
ax.set_ylim(0, trial_frequency_df["image_count"].max() * 1.15)

save_figure(fig, "05_trials_per_image")

# %% Original notebook cell 65
# 6. Sınıf dengesi analizi
balance_records = []

for dataset in DATASET_ORDER:

    subset = human_trials_df.loc[
        human_trials_df["dataset"] == dataset
    ]

    counts = (
        subset["category"]
        .value_counts()
        .reindex(category_distribution_df["category"], fill_value=0)
    )

    mean_count = counts.mean()

    balance_records.append({
        "dataset": dataset,
        "categories": int((counts > 0).sum()),
        "min_samples": counts.min(),
        "max_samples": counts.max(),
        "mean_samples": mean_count,
        "std_samples": counts.std(ddof=0),
        "imbalance_ratio": (
            counts.max() / counts.min()
            if counts.min() > 0 else np.inf
        ),
        "coefficient_of_variation_pct": (
            counts.std(ddof=0) / mean_count * 100
            if mean_count > 0 else np.nan
        ),
        "perfectly_balanced": bool(
            counts.nunique() == 1 and counts.min() > 0
        )
    })

class_balance_df = pd.DataFrame(balance_records)

print("\n5. SINIF DENGESİ ANALİZİ")
display(class_balance_df.round(4))

save_table(class_balance_df, "06_class_balance")


# 7. Genel deney tasarımı özeti
print("\nVISUALLIMIT — Deney Tasarımı Özeti")
print("=" * 60)

print("Veri seti sayısı:", human_trials_df["dataset"].nunique())
print("Nesne kategorisi sayısı:", human_trials_df["category"].nunique())
print("Toplam deney koşulu:", len(condition_distribution_df))
print("Toplam insan deney kaydı:", len(human_trials_df))
print("Toplam model görüntüsü:", len(image_metadata_df))

print(
    "Görüntü başına ortalama insan yanıtı:",
    human_image_performance_df["human_trials"].mean()
)

print(
    "Tam dengeli veri seti sayısı:",
    class_balance_df["perfectly_balanced"].sum()
)

print("\nKaydedilen analiz tablosu: 6")
print("Oluşturulan grafik: 5")
print("Kaydedilen grafik dosyası: 10 (PNG + SVG)")

print("\nBAŞARILI: Veri dağılımı analizi tamamlandı.")
