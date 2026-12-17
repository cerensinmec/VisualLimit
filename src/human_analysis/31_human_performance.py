# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 67
# 1. Genel insan performansı
total_trials = len(human_trials_df)
correct_trials = int(human_trials_df["is_correct"].sum())
incorrect_trials = total_trials - correct_trials

n_categories = human_trials_df["category"].nunique()
CHANCE_LEVEL = 100 / n_categories

overall_accuracy = correct_trials / total_trials * 100

overall_performance_df = pd.DataFrame([{
    "total_trials": total_trials,
    "correct_trials": correct_trials,
    "incorrect_trials": incorrect_trials,
    "accuracy_pct": overall_accuracy,
    "error_rate_pct": 100 - overall_accuracy,
    "chance_level_pct": CHANCE_LEVEL,
    "above_chance_pp": overall_accuracy - CHANCE_LEVEL,
    "chance_ratio": overall_accuracy / CHANCE_LEVEL
}])

print("1. GENEL İNSAN PERFORMANSI")
display(overall_performance_df.round(4))

save_table(overall_performance_df, "07_overall_human_performance")


# Grafik 1 — Genel insan doğruluğu
fig, ax = plt.subplots(figsize=(8, 6))

ax.pie(
    [correct_trials, incorrect_trials],
    labels=["Correct", "Incorrect"],
    colors=[HUMAN_COLOR, "#CBD5E1"],
    autopct="%1.2f%%",
    startangle=90,
    pctdistance=0.78,
    wedgeprops={"width": 0.35, "edgecolor": "white"}
)

ax.text(
    0, 0.08,
    f"{overall_accuracy:.2f}%",
    ha="center",
    va="center",
    fontsize=28,
    fontweight="bold"
)

ax.text(
    0, -0.15,
    f"{total_trials:,} trials",
    ha="center",
    fontsize=12,
    color="#64748B"
)

ax.set_title("Overall Human Recognition Accuracy")

save_figure(fig, "06_overall_human_accuracy")


# 2. Veri seti bazlı insan performansı
human_dataset_performance_df = (
    human_trials_df
    .groupby("dataset")
    .agg(
        total_trials=("is_correct", "size"),
        correct_trials=("is_correct", "sum"),
        accuracy=("is_correct", "mean")
    )
    .reindex(DATASET_ORDER)
    .reset_index()
)

human_dataset_performance_df["incorrect_trials"] = (
    human_dataset_performance_df["total_trials"]
    - human_dataset_performance_df["correct_trials"]
)

human_dataset_performance_df["accuracy_pct"] = (
    human_dataset_performance_df["accuracy"] * 100
)

human_dataset_performance_df["error_rate_pct"] = (
    100 - human_dataset_performance_df["accuracy_pct"]
)

human_dataset_performance_df["above_chance_pp"] = (
    human_dataset_performance_df["accuracy_pct"] - CHANCE_LEVEL
)

human_dataset_performance_df["chance_ratio"] = (
    human_dataset_performance_df["accuracy_pct"] / CHANCE_LEVEL
)

human_dataset_performance_df["performance_rank"] = (
    human_dataset_performance_df["accuracy_pct"]
    .rank(ascending=False, method="min")
    .astype(int)
)

print("\n2. VERİ SETİ BAZLI İNSAN PERFORMANSI")
display(human_dataset_performance_df.round(4))

save_table(
    human_dataset_performance_df,
    "08_human_dataset_performance"
)


# Grafik 2 — Veri seti bazlı doğruluk
fig, ax = plt.subplots(figsize=(13, 6))

bars = ax.bar(
    [DATASET_LABELS[d] for d in DATASET_ORDER],
    human_dataset_performance_df["accuracy_pct"],
    color=[DATASET_COLORS[d] for d in DATASET_ORDER],
    width=0.65
)

ax.bar_label(bars, fmt="%.2f%%", padding=5)

ax.axhline(
    CHANCE_LEVEL,
    color="#DC2626",
    linestyle="--",
    linewidth=1.5,
    label=f"Chance Level ({CHANCE_LEVEL:.2f}%)"
)

ax.axhline(
    overall_accuracy,
    color="#334155",
    linestyle=":",
    linewidth=1.5,
    label=f"Overall Accuracy ({overall_accuracy:.2f}%)"
)

ax.set_ylim(0, 108)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Human Recognition Accuracy Across Datasets")
ax.tick_params(axis="x", rotation=15)
ax.legend()

save_figure(fig, "07_human_dataset_accuracy")

# %% Original notebook cell 68
# 3. Mikro ve makro doğruluk
category_accuracy_df = (
    human_trials_df
    .groupby("category")["is_correct"]
    .mean()
    .mul(100)
    .reset_index(name="accuracy_pct")
)

micro_accuracy = overall_accuracy

macro_dataset_accuracy = (
    human_dataset_performance_df["accuracy_pct"].mean()
)

macro_category_accuracy = (
    category_accuracy_df["accuracy_pct"].mean()
)

macro_image_accuracy = (
    human_image_performance_df["human_accuracy_pct"].mean()
)

accuracy_metrics_df = pd.DataFrame({
    "metric": [
        "Micro Accuracy",
        "Macro Dataset Accuracy",
        "Macro Category Accuracy",
        "Macro Image Accuracy",
        "Chance Level"
    ],
    "accuracy_pct": [
        micro_accuracy,
        macro_dataset_accuracy,
        macro_category_accuracy,
        macro_image_accuracy,
        CHANCE_LEVEL
    ]
})

print("\n3. MİKRO VE MAKRO DOĞRULUK")
display(accuracy_metrics_df.round(4))

save_table(accuracy_metrics_df, "09_accuracy_metrics")


# Grafik 3 — Mikro ve makro doğruluk karşılaştırması
fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.barh(
    accuracy_metrics_df["metric"],
    accuracy_metrics_df["accuracy_pct"],
    color=[
        HUMAN_COLOR,
        "#0D9488",
        "#7C3AED",
        "#EA580C",
        "#94A3B8"
    ]
)

ax.bar_label(bars, fmt="%.2f%%", padding=5)
ax.invert_yaxis()

ax.set_xlim(0, 110)
ax.set_xlabel("Accuracy (%)")
ax.set_title("Micro and Macro Accuracy Comparison")

save_figure(fig, "08_micro_macro_accuracy")

# %% Original notebook cell 69
# 4. Veri setleri arasındaki performans farkı
performance_ranking_df = (
    human_dataset_performance_df
    .sort_values("accuracy_pct", ascending=False)
    .reset_index(drop=True)
)

best_accuracy = performance_ranking_df["accuracy_pct"].max()

performance_ranking_df["gap_from_best_pp"] = (
    best_accuracy - performance_ranking_df["accuracy_pct"]
)

performance_ranking_df["difference_from_overall_pp"] = (
    performance_ranking_df["accuracy_pct"] - overall_accuracy
)

print("\n4. VERİ SETİ PERFORMANS SIRALAMASI")
display(performance_ranking_df[[
    "performance_rank",
    "dataset",
    "accuracy_pct",
    "gap_from_best_pp",
    "difference_from_overall_pp"
]].round(4))

save_table(performance_ranking_df, "10_dataset_performance_ranking")


# Grafik 4 — Performans sıralaması
fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.barh(
    performance_ranking_df["dataset"].map(DATASET_LABELS),
    performance_ranking_df["accuracy_pct"],
    color=performance_ranking_df["dataset"].map(DATASET_COLORS)
)

ax.bar_label(bars, fmt="%.2f%%", padding=5)
ax.invert_yaxis()

ax.axvline(
    overall_accuracy,
    color="#334155",
    linestyle="--",
    label="Overall Accuracy"
)

ax.set_xlim(0, 110)
ax.set_xlabel("Accuracy (%)")
ax.set_title("Human Performance Ranking by Dataset")
ax.legend()

save_figure(fig, "09_human_performance_ranking")


# 5. Görüntü bazlı insan başarı dağılımı
image_accuracy_distribution_df = (
    human_image_performance_df["human_accuracy_pct"]
    .value_counts()
    .sort_index()
    .rename_axis("accuracy_pct")
    .reset_index(name="image_count")
)

image_accuracy_distribution_df["image_share_pct"] = (
    image_accuracy_distribution_df["image_count"]
    / len(human_image_performance_df) * 100
)

print("\n5. GÖRÜNTÜ BAZLI İNSAN BAŞARI DAĞILIMI")
display(image_accuracy_distribution_df.round(4))

save_table(
    image_accuracy_distribution_df,
    "11_image_accuracy_distribution"
)


# Grafik 5 — Görüntü bazlı başarı dağılımı
fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    image_accuracy_distribution_df["accuracy_pct"].map(
        lambda value: f"{value:.0f}%"
    ),
    image_accuracy_distribution_df["image_count"],
    color=HUMAN_COLOR,
    width=0.6
)

ax.bar_label(bars, padding=5)

ax.set_title("Distribution of Image-Level Human Accuracy")
ax.set_xlabel("Human Accuracy per Image")
ax.set_ylabel("Number of Images")

ax.set_ylim(
    0,
    image_accuracy_distribution_df["image_count"].max() * 1.18
)

save_figure(fig, "10_image_accuracy_distribution")

# %% Original notebook cell 70
# 6. Doğru ve yanlış yanıt dağılımı
fig, ax = plt.subplots(figsize=(13, 6))

labels = [
    DATASET_LABELS[d] for d in DATASET_ORDER
]

correct_bars = ax.bar(
    labels,
    human_dataset_performance_df["correct_trials"],
    color=HUMAN_COLOR,
    label="Correct"
)

incorrect_bars = ax.bar(
    labels,
    human_dataset_performance_df["incorrect_trials"],
    bottom=human_dataset_performance_df["correct_trials"],
    color="#CBD5E1",
    label="Incorrect"
)

ax.bar_label(
    correct_bars,
    label_type="center",
    color="white",
    fontsize=10
)

ax.bar_label(
    incorrect_bars,
    label_type="center",
    color="#334155",
    fontsize=10
)

ax.set_title("Correct and Incorrect Human Responses")
ax.set_ylabel("Number of Trials")
ax.tick_params(axis="x", rotation=15)
ax.legend()

save_figure(fig, "11_correct_incorrect_responses")


# 7. Sonuç tutarlılığı kontrolleri
assert (
    human_dataset_performance_df["total_trials"].sum()
    == total_trials
)

assert (
    human_dataset_performance_df["correct_trials"].sum()
    == correct_trials
)

assert (
    image_accuracy_distribution_df["image_count"].sum()
    == len(image_metadata_df)
)

assert np.isclose(micro_accuracy, macro_image_accuracy)


# 8. Genel araştırma bulguları
best_dataset = performance_ranking_df.iloc[0]
worst_dataset = performance_ranking_df.iloc[-1]

performance_gap = (
    best_dataset["accuracy_pct"]
    - worst_dataset["accuracy_pct"]
)

print("\nVISUALLIMIT — İnsan Algısal Performans Özeti")
print("=" * 60)

print(f"Toplam deney kaydı: {total_trials:,}")
print(f"Doğru yanıt: {correct_trials:,}")
print(f"Yanlış yanıt: {incorrect_trials:,}")
print(f"Genel doğruluk: %{overall_accuracy:.2f}")
print(f"Rastgele tahmin seviyesi: %{CHANCE_LEVEL:.2f}")
print(f"Rastgele tahmin üzerindeki fark: {overall_accuracy - CHANCE_LEVEL:.2f} pp")

print("\nEn yüksek doğruluğa sahip veri seti:")
print(
    f"{DATASET_LABELS[best_dataset['dataset']]} "
    f"— %{best_dataset['accuracy_pct']:.2f}"
)

print("\nEn düşük doğruluğa sahip veri seti:")
print(
    f"{DATASET_LABELS[worst_dataset['dataset']]} "
    f"— %{worst_dataset['accuracy_pct']:.2f}"
)

print(f"\nPerformans farkı: {performance_gap:.2f} pp")

print("\nKaydedilen analiz tablosu: 5")
print("Oluşturulan grafik: 6")
print("Kaydedilen grafik dosyası: 12 (PNG + SVG)")

print("\nBAŞARILI: İnsan algısal performans analizi tamamlandı.")
