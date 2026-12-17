# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 79
# VISUALLIMIT — Category-Level Perceptual Robustness

# 1. Kategori bazlı performans tabloları

def calculate_category_performance(group_columns):
    result = (
        human_trials_df
        .groupby(group_columns, observed=True)
        .agg(
            total_trials=("is_correct", "size"),
            correct_trials=("is_correct", "sum"),
            accuracy=("is_correct", "mean")
        )
        .reset_index()
    )

    result["incorrect_trials"] = (
        result["total_trials"] - result["correct_trials"]
    )

    result["accuracy_pct"] = result["accuracy"] * 100
    result["error_rate_pct"] = 100 - result["accuracy_pct"]
    result["above_chance_pp"] = result["accuracy_pct"] - CHANCE_LEVEL

    return result


category_performance_df = calculate_category_performance(
    ["category"]
).sort_values("accuracy_pct", ascending=False)

dataset_category_df = calculate_category_performance(
    ["dataset", "category"]
)

condition_category_df = calculate_category_performance(
    ["dataset", "condition_normalized", "category"]
).merge(
    condition_mapping_df,
    on=["dataset", "condition_normalized"],
    validate="many_to_one"
)

CATEGORY_ORDER = sorted(human_trials_df["category"].unique())

assert len(category_performance_df) == 16
assert len(dataset_category_df) == 96
assert len(condition_category_df) == 656

for frame in [
    category_performance_df,
    dataset_category_df,
    condition_category_df
]:
    assert frame["total_trials"].sum() == len(human_trials_df)
    assert frame["correct_trials"].sum() == human_trials_df["is_correct"].sum()

print("1. GENEL KATEGORİ PERFORMANSI")
display(category_performance_df.round(4))

save_table(category_performance_df, "18_category_performance")
save_table(dataset_category_df, "19_dataset_category_performance")


# 2. Kategori bazlı referans performansı

category_reference_df = (
    condition_category_df
    .loc[condition_category_df["is_reference"]]
    [["dataset", "category", "accuracy_pct"]]
    .rename(columns={
        "accuracy_pct": "reference_accuracy_pct"
    })
)

condition_category_df = condition_category_df.merge(
    category_reference_df,
    on=["dataset", "category"],
    validate="many_to_one"
)

condition_category_df["accuracy_loss_pp"] = (
    condition_category_df["reference_accuracy_pct"]
    - condition_category_df["accuracy_pct"]
)

condition_category_df["relative_loss_pct"] = (
    condition_category_df["accuracy_loss_pp"]
    / condition_category_df["reference_accuracy_pct"]
    .replace(0, np.nan) * 100
)

condition_category_df["retained_performance_pct"] = (
    condition_category_df["accuracy_pct"]
    / condition_category_df["reference_accuracy_pct"]
    .replace(0, np.nan) * 100
)

condition_category_df["chance_adjusted_retention_pct"] = (
    condition_category_df["accuracy_pct"] - CHANCE_LEVEL
) / (
    condition_category_df["reference_accuracy_pct"] - CHANCE_LEVEL
).where(
    condition_category_df["reference_accuracy_pct"] > CHANCE_LEVEL
) * 100

condition_category_df = (
    condition_category_df
    .sort_values(["dataset", "category", "condition_rank"])
    .reset_index(drop=True)
)

condition_category_df["step_accuracy_change_pp"] = (
    condition_category_df
    .groupby(["dataset", "category"], observed=True)["accuracy_pct"]
    .diff()
)

save_table(
    condition_category_df,
    "20_condition_category_performance"
)

# %% Original notebook cell 80
# 3. Kategori bazlı dayanıklılık ve normalize AUC

robustness_records = []

for (dataset, category), subset in condition_category_df.groupby(
    ["dataset", "category"], observed=True
):

    subset = subset.sort_values("condition_rank")

    reference = subset.iloc[0]
    final = subset.iloc[-1]

    is_binary = bool(reference["is_binary"])

    x = subset["normalized_condition_rank"].to_numpy()
    y = subset["accuracy_pct"].to_numpy()

    adjusted_y = subset[
        "chance_adjusted_retention_pct"
    ].to_numpy()

    accuracy_auc = (
        np.trapezoid(y, x)
        if not is_binary
        else np.nan
    )

    retention_auc = (
        np.trapezoid(adjusted_y, x)
        if not is_binary and np.isfinite(adjusted_y).all()
        else np.nan
    )

    changes = subset["step_accuracy_change_pp"].dropna()

    robustness_records.append({
        "dataset": dataset,
        "category": category,
        "condition_count": len(subset),
        "reference_accuracy_pct": reference["accuracy_pct"],
        "final_accuracy_pct": final["accuracy_pct"],
        "total_loss_pp": final["accuracy_loss_pp"],
        "relative_loss_pct": final["relative_loss_pct"],
        "retained_performance_pct": final["retained_performance_pct"],
        "mean_accuracy_pct": (
            subset["correct_trials"].sum()
            / subset["total_trials"].sum() * 100
        ),
        "minimum_accuracy_pct": y.min(),
        "maximum_accuracy_pct": y.max(),
        "largest_step_loss_pp": max(0, -changes.min()),
        "increasing_steps": int((changes > 0).sum()),
        "accuracy_auc_pct": accuracy_auc,
        "retention_auc_pct": retention_auc,
        "is_binary": is_binary
    })

category_robustness_df = pd.DataFrame(robustness_records)

continuous_robustness_df = category_robustness_df.loc[
    ~category_robustness_df["is_binary"]
].copy()

save_table(
    category_robustness_df,
    "21_category_robustness"
)

print("\n2. KATEGORİ BAZLI DAYANIKLILIK")
display(category_robustness_df.round(4))

# %% Original notebook cell 81
# 4. Genel kategori dayanıklılık sıralaması

category_ranking_df = (
    continuous_robustness_df
    .groupby("category", observed=True)
    .agg(
        mean_reference_accuracy_pct=("reference_accuracy_pct", "mean"),
        mean_final_accuracy_pct=("final_accuracy_pct", "mean"),
        mean_loss_pp=("total_loss_pp", "mean"),
        mean_relative_loss_pct=("relative_loss_pct", "mean"),
        mean_accuracy_auc_pct=("accuracy_auc_pct", "mean"),
        mean_retention_auc_pct=("retention_auc_pct", "mean"),
        valid_retention_auc_count=("retention_auc_pct", "count"),
        std_accuracy_auc_pct=("accuracy_auc_pct", "std"),
        worst_distortion_auc_pct=("accuracy_auc_pct", "min"),
        best_distortion_auc_pct=("accuracy_auc_pct", "max")
    )
    .reset_index()
    .sort_values("mean_accuracy_auc_pct", ascending=False)
    .reset_index(drop=True)
)

category_ranking_df["robustness_rank"] = (
    category_ranking_df["mean_accuracy_auc_pct"]
    .rank(method="min", ascending=False)
    .astype(int)
)

save_table(
    category_ranking_df,
    "22_category_robustness_ranking"
)

print("\n3. GENEL KATEGORİ DAYANIKLILIK SIRALAMASI")
display(category_ranking_df.round(4))


# 5. Her veri setindeki en dayanıklı ve hassas kategoriler

extreme_records = []

for dataset in DATASET_ORDER:

    subset = category_robustness_df.loc[
        category_robustness_df["dataset"] == dataset
    ]

    metric = (
        "retained_performance_pct"
        if dataset == "power-equalisation"
        else "accuracy_auc_pct"
    )

    valid_subset = subset.dropna(subset=[metric])

    best_value = valid_subset[metric].max()
    worst_value = valid_subset[metric].min()

    best_categories = valid_subset.loc[
        np.isclose(valid_subset[metric], best_value),
        "category"
    ]

    worst_categories = valid_subset.loc[
        np.isclose(valid_subset[metric], worst_value),
        "category"
    ]

    extreme_records.append({
        "dataset": dataset,
        "ranking_metric": metric,
        "most_robust_categories": ", ".join(best_categories),
        "best_score": best_value,
        "most_sensitive_categories": ", ".join(worst_categories),
        "worst_score": worst_value,
        "score_gap": best_value - worst_value
    })

category_extremes_df = pd.DataFrame(extreme_records)

save_table(
    category_extremes_df,
    "23_category_robustness_extremes"
)

print("\n4. EN DAYANIKLI VE EN HASSAS KATEGORİLER")
display(category_extremes_df.round(4))

# %% Original notebook cell 82
# 6. Power Equalisation özel kategori analizi

power_category_df = (
    category_robustness_df
    .loc[category_robustness_df["is_binary"]]
    .sort_values("total_loss_pp", ascending=False)
    .reset_index(drop=True)
)

save_table(
    power_category_df,
    "24_power_equalisation_categories"
)

print("\n5. POWER EQUALISATION — KATEGORİ ANALİZİ")

display(power_category_df[[
    "category",
    "reference_accuracy_pct",
    "final_accuracy_pct",
    "total_loss_pp",
    "relative_loss_pct",
    "retained_performance_pct"
]].round(4))


# Grafik 18 — Genel kategori doğruluğu

plot_df = category_performance_df.sort_values("accuracy_pct")

fig, ax = plt.subplots(figsize=(12, 8))

bars = ax.barh(
    plot_df["category"],
    plot_df["accuracy_pct"],
    color=HUMAN_COLOR
)

ax.bar_label(bars, fmt="%.2f%%", padding=5)

ax.axvline(
    human_trials_df["is_correct"].mean() * 100,
    color="#334155",
    linestyle="--",
    label="Overall Human Accuracy"
)

ax.axvline(
    CHANCE_LEVEL,
    color="#DC2626",
    linestyle=":",
    label="Chance Level"
)

ax.set_xlim(0, 110)
ax.set_xlabel("Human Accuracy (%)")
ax.set_ylabel("Object Category")
ax.set_title("Human Recognition Accuracy by Object Category")
ax.legend(loc="lower right")

save_figure(fig, "18_category_accuracy")


# Grafik 19 — Veri seti × kategori doğruluk matrisi

dataset_category_matrix = (
    dataset_category_df
    .pivot(
        index="category",
        columns="dataset",
        values="accuracy_pct"
    )
    .reindex(index=CATEGORY_ORDER, columns=DATASET_ORDER)
)

dataset_category_matrix.columns = [
    DATASET_LABELS[d] for d in DATASET_ORDER
]

fig, ax = plt.subplots(figsize=(13, 10))

sns.heatmap(
    dataset_category_matrix,
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    vmin=0,
    vmax=100,
    linewidths=0.5,
    cbar_kws={"label": "Human Accuracy (%)"},
    ax=ax
)

ax.set_title("Object Category Performance Across Visual Distortions")
ax.set_xlabel("Distortion Type")
ax.set_ylabel("Object Category")
ax.tick_params(axis="x", rotation=25)
ax.tick_params(axis="y", rotation=0)

save_figure(fig, "19_dataset_category_heatmap")


# Grafik 20 — Koşul × kategori doğruluk matrisleri

fig, axes = plt.subplots(2, 3, figsize=(23, 16))

for ax, dataset in zip(axes.flat, DATASET_ORDER):

    subset = condition_category_df.loc[
        condition_category_df["dataset"] == dataset
    ]

    matrix = (
        subset.pivot(
            index="category",
            columns="condition_normalized",
            values="accuracy_pct"
        )
        .reindex(
            index=CATEGORY_ORDER,
            columns=CONDITION_ORDER[dataset]
        )
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".0f",
        annot_kws={"fontsize": 8},
        cmap="YlGnBu",
        vmin=0,
        vmax=100,
        linewidths=0.3,
        cbar=False,
        ax=ax
    )

    ax.set_title(DATASET_LABELS[dataset])
    ax.set_xlabel(CONDITION_PARAMETERS[dataset])
    ax.set_ylabel("Object Category")
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)

fig.suptitle(
    "Category Recognition Across Distortion Conditions",
    fontsize=20,
    fontweight="bold"
)

save_figure(fig, "20_condition_category_heatmaps")


# Grafik 21 — Kategori bazlı AUC dayanıklılık matrisi

continuous_datasets = [
    d for d in DATASET_ORDER
    if d != "power-equalisation"
]

auc_matrix = (
    continuous_robustness_df
    .pivot(
        index="category",
        columns="dataset",
        values="accuracy_auc_pct"
    )
    .reindex(
        index=category_ranking_df["category"],
        columns=continuous_datasets
    )
)

auc_matrix.columns = [
    DATASET_LABELS[d] for d in continuous_datasets
]

fig, ax = plt.subplots(figsize=(12, 10))

sns.heatmap(
    auc_matrix,
    annot=True,
    fmt=".1f",
    cmap="RdYlGn",
    vmin=0,
    vmax=100,
    linewidths=0.5,
    cbar_kws={"label": "Normalized-Rank Accuracy AUC (%)"},
    ax=ax
)

ax.set_title("Category-Level Perceptual Robustness")
ax.set_xlabel("Distortion Type")
ax.set_ylabel("Object Category")
ax.tick_params(axis="x", rotation=25)
ax.tick_params(axis="y", rotation=0)

save_figure(fig, "21_category_robustness_heatmap")


# Grafik 22 — Genel kategori dayanıklılık sıralaması

plot_df = category_ranking_df.sort_values(
    "mean_accuracy_auc_pct"
)

fig, ax = plt.subplots(figsize=(12, 8))

bars = ax.barh(
    plot_df["category"],
    plot_df["mean_accuracy_auc_pct"],
    color=HUMAN_COLOR
)

ax.bar_label(bars, fmt="%.2f", padding=5)

ax.set_xlim(0, 110)
ax.set_xlabel("Mean Normalized-Rank Accuracy AUC (%)")
ax.set_ylabel("Object Category")
ax.set_title("Overall Category Robustness Ranking")

save_figure(fig, "22_category_robustness_ranking")


# Grafik 23 — Referans ve son koşul arasındaki kayıp

loss_matrix = (
    category_robustness_df
    .pivot(
        index="category",
        columns="dataset",
        values="total_loss_pp"
    )
    .reindex(
        index=CATEGORY_ORDER,
        columns=DATASET_ORDER
    )
)

loss_matrix.columns = [
    DATASET_LABELS[d] for d in DATASET_ORDER
]

fig, ax = plt.subplots(figsize=(13, 10))

sns.heatmap(
    loss_matrix,
    annot=True,
    fmt=".1f",
    cmap="RdBu_r",
    center=0,
    vmin=-100,
    vmax=100,
    linewidths=0.5,
    cbar_kws={"label": "Accuracy Loss (Percentage Points)"},
    ax=ax
)

ax.set_title("Category Sensitivity to Visual Information Loss")
ax.set_xlabel("Distortion Type")
ax.set_ylabel("Object Category")
ax.tick_params(axis="x", rotation=25)
ax.tick_params(axis="y", rotation=0)

save_figure(fig, "23_category_sensitivity_heatmap")


# Grafik 24 — Power Equalisation kategori karşılaştırması

plot_df = power_category_df.sort_values("total_loss_pp")

fig, ax = plt.subplots(figsize=(13, 9))

y = np.arange(len(plot_df))
height = 0.36

reference_bars = ax.barh(
    y + height / 2,
    plot_df["reference_accuracy_pct"],
    height,
    color=HUMAN_COLOR,
    label="Original"
)

power_bars = ax.barh(
    y - height / 2,
    plot_df["final_accuracy_pct"],
    height,
    color=DATASET_COLORS["power-equalisation"],
    label="Power Equalised"
)

ax.bar_label(reference_bars, fmt="%.1f", padding=3, fontsize=8)
ax.bar_label(power_bars, fmt="%.1f", padding=3, fontsize=8)

ax.set_yticks(y)
ax.set_yticklabels(plot_df["category"])
ax.set_xlim(0, 115)
ax.set_xlabel("Human Accuracy (%)")
ax.set_title("Effect of Power Equalisation by Object Category")
ax.legend(loc="lower right")

save_figure(fig, "24_power_equalisation_categories")

# %% Original notebook cell 83
# 7. Sonuç tutarlılığı kontrolleri

assert len(category_reference_df) == 96
assert len(category_robustness_df) == 96
assert len(continuous_robustness_df) == 80
assert len(category_ranking_df) == 16
assert len(category_extremes_df) == 6
assert len(power_category_df) == 16

assert continuous_robustness_df[
    "accuracy_auc_pct"
].between(0, 100).all()

assert power_category_df["accuracy_auc_pct"].isna().all()

assert condition_category_df["accuracy_pct"].between(
    0, 100
).all()

assert np.isclose(
    condition_category_df.loc[
        condition_category_df["is_reference"],
        "accuracy_loss_pp"
    ],
    0
).all()


# 8. Genel araştırma özeti

best_accuracy = category_performance_df.iloc[0]
worst_accuracy = category_performance_df.iloc[-1]

best_robustness = category_ranking_df.iloc[0]
worst_robustness = category_ranking_df.iloc[-1]

print("\nVISUALLIMIT — Kategori Bazlı Analiz Özeti")
print("=" * 60)

print("Nesne kategorisi:", len(CATEGORY_ORDER))
print("Veri seti × kategori:", len(dataset_category_df))
print("Koşul × kategori:", len(condition_category_df))
print("AUC hesaplanan kombinasyon:", len(continuous_robustness_df))

print("\nEn yüksek genel doğruluk:")
print(
    f"{best_accuracy['category']} | "
    f"%{best_accuracy['accuracy_pct']:.2f}"
)

print("\nEn düşük genel doğruluk:")
print(
    f"{worst_accuracy['category']} | "
    f"%{worst_accuracy['accuracy_pct']:.2f}"
)

print("\nEn dayanıklı kategori:")
print(
    f"{best_robustness['category']} | "
    f"AUC: {best_robustness['mean_accuracy_auc_pct']:.2f}"
)

print("\nEn hassas kategori:")
print(
    f"{worst_robustness['category']} | "
    f"AUC: {worst_robustness['mean_accuracy_auc_pct']:.2f}"
)

print("\nPower Equalisation — en yüksek performans kaybı:")
print(
    f"{power_category_df.iloc[0]['category']} | "
    f"{power_category_df.iloc[0]['total_loss_pp']:.2f} pp"
)

print("\nKaydedilen analiz tablosu: 7")
print("Oluşturulan grafik: 7")
print("Kaydedilen grafik dosyası: 14 (PNG + SVG)")

print("\nBAŞARILI: Kategori bazlı algısal dayanıklılık analizi tamamlandı.")
