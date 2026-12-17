# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 72
# 1. Deney koşullarının bilimsel sıralaması
CONDITION_ORDER = {
    "contrast": [
        "c100", "c50", "c30", "c15",
        "c10", "c05", "c03", "c01"
    ],
    "low-pass": [
        "0", "1", "3", "5", "7", "10", "15", "40"
    ],
    "high-pass": [
        "inf", "3", "1.5", "1", "0.7",
        "0.55", "0.45", "0.4"
    ],
    "uniform-noise": [
        "0", "0.03", "0.05", "0.1",
        "0.2", "0.35", "0.6", "0.9"
    ],
    "phase-scrambling": [
        "0", "30", "60", "90", "120", "150", "180"
    ],
    "power-equalisation": ["0", "pow"]
}

CONDITION_PARAMETERS = {
    "contrast": "Contrast (%)",
    "low-pass": "Gaussian Sigma",
    "high-pass": "Gaussian Sigma",
    "uniform-noise": "Noise Width",
    "phase-scrambling": "Phase Noise (Degrees)",
    "power-equalisation": "Spectral Transformation"
}

CONDITION_ORDER = {
    dataset: [normalize_condition(c) for c in conditions]
    for dataset, conditions in CONDITION_ORDER.items()
}

# Gerçek veri ile tanımlanan koşulların doğrulanması
condition_records = []

for dataset, conditions in CONDITION_ORDER.items():

    observed = set(
        human_trials_df.loc[
            human_trials_df["dataset"] == dataset,
            "condition_normalized"
        ].unique()
    )

    expected = set(conditions)

    if observed != expected:
        raise ValueError(
            f"{dataset}: koşul uyuşmazlığı\n"
            f"Eksik: {expected - observed}\n"
            f"Beklenmeyen: {observed - expected}"
        )

    for rank, condition in enumerate(conditions):

        condition_records.append({
            "dataset": dataset,
            "condition_normalized": condition,
            "condition_rank": rank,
            "parameter": CONDITION_PARAMETERS[dataset],
            "is_reference": rank == 0,
            "is_binary": dataset == "power-equalisation",
            "normalized_condition_rank": (
                rank / (len(conditions) - 1)
                if dataset != "power-equalisation"
                else np.nan
            )
        })

condition_mapping_df = pd.DataFrame(condition_records)

print("1. DENEY KOŞULLARININ DOĞRULANMASI")
display(condition_mapping_df)

save_table(condition_mapping_df, "12_condition_mapping")

# %% Original notebook cell 73
# 2. Koşul bazlı insan performansı
human_condition_performance_df = (
    human_trials_df
    .groupby(["dataset", "condition_normalized"])
    .agg(
        total_trials=("is_correct", "size"),
        correct_trials=("is_correct", "sum"),
        accuracy=("is_correct", "mean")
    )
    .reset_index()
    .merge(
        condition_mapping_df,
        on=["dataset", "condition_normalized"],
        validate="one_to_one"
    )
)

human_condition_performance_df["dataset"] = pd.Categorical(
    human_condition_performance_df["dataset"],
    categories=DATASET_ORDER,
    ordered=True
)

human_condition_performance_df = (
    human_condition_performance_df
    .sort_values(["dataset", "condition_rank"])
    .reset_index(drop=True)
)

human_condition_performance_df["incorrect_trials"] = (
    human_condition_performance_df["total_trials"]
    - human_condition_performance_df["correct_trials"]
)

human_condition_performance_df["accuracy_pct"] = (
    human_condition_performance_df["accuracy"] * 100
)

human_condition_performance_df["error_rate_pct"] = (
    100 - human_condition_performance_df["accuracy_pct"]
)

human_condition_performance_df["above_chance_pp"] = (
    human_condition_performance_df["accuracy_pct"]
    - CHANCE_LEVEL
)


# 3. Referans koşula göre performans kaybı
reference_accuracy = (
    human_condition_performance_df
    .loc[human_condition_performance_df["is_reference"]]
    .set_index("dataset")["accuracy_pct"]
    .to_dict()
)

human_condition_performance_df["reference_accuracy_pct"] = (
    human_condition_performance_df["dataset"]
    .map(reference_accuracy)
    .astype(float)
)

human_condition_performance_df["accuracy_loss_pp"] = (
    human_condition_performance_df["reference_accuracy_pct"]
    - human_condition_performance_df["accuracy_pct"]
)

human_condition_performance_df["relative_loss_pct"] = (
    human_condition_performance_df["accuracy_loss_pp"]
    / human_condition_performance_df["reference_accuracy_pct"]
    .replace(0, np.nan) * 100
)

human_condition_performance_df["retained_performance_pct"] = (
    human_condition_performance_df["accuracy_pct"]
    / human_condition_performance_df["reference_accuracy_pct"]
    .replace(0, np.nan) * 100
)

human_condition_performance_df["chance_adjusted_retention_pct"] = (
    human_condition_performance_df["above_chance_pp"]
    / (
        human_condition_performance_df["reference_accuracy_pct"]
        - CHANCE_LEVEL
    ).where(
        human_condition_performance_df["reference_accuracy_pct"]
        > CHANCE_LEVEL
    ) * 100
)

human_condition_performance_df["step_accuracy_change_pp"] = (
    human_condition_performance_df
    .groupby("dataset", observed=True)["accuracy_pct"]
    .diff()
)

print("\n2. KOŞUL BAZLI İNSAN PERFORMANSI")

display(
    human_condition_performance_df[[
        "dataset",
        "condition_normalized",
        "condition_rank",
        "total_trials",
        "accuracy_pct",
        "accuracy_loss_pp",
        "relative_loss_pct",
        "retained_performance_pct",
        "step_accuracy_change_pp"
    ]].round(4)
)

save_table(
    human_condition_performance_df,
    "13_human_condition_performance"
)


# Grafik 1 — Gözlemlenen performans eğrileri
fig, axes = plt.subplots(2, 3, figsize=(20, 11))

for ax, dataset in zip(axes.flat, DATASET_ORDER):

    subset = human_condition_performance_df.loc[
        human_condition_performance_df["dataset"] == dataset
    ]

    x = subset["condition_rank"].to_numpy()
    y = subset["accuracy_pct"].to_numpy()

    if dataset == "power-equalisation":

        bars = ax.bar(
            x, y,
            color=DATASET_COLORS[dataset],
            width=0.5
        )

        ax.bar_label(bars, fmt="%.1f%%", padding=4)

    else:

        ax.plot(
            x, y,
            color=DATASET_COLORS[dataset],
            marker="o",
            linewidth=2.5,
            markersize=7
        )

        ax.fill_between(
            x, 0, y,
            color=DATASET_COLORS[dataset],
            alpha=0.08
        )

        for xi, yi in zip(x, y):
            ax.annotate(
                f"{yi:.1f}%",
                (xi, yi),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=9
            )

    ax.axhline(
        CHANCE_LEVEL,
        color="#DC2626",
        linestyle="--",
        linewidth=1.3,
        label="Chance Level"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(subset["condition_normalized"])
    ax.set_title(DATASET_LABELS[dataset])
    ax.set_xlabel(CONDITION_PARAMETERS[dataset])
    ax.set_ylabel("Human Accuracy (%)")
    ax.set_ylim(0, 112)
    ax.legend(loc="lower left")

fig.suptitle(
    "Human Recognition Under Visual Distortions",
    fontsize=20,
    fontweight="bold"
)

save_figure(fig, "12_human_condition_curves")


# Grafik 2 — Referans koşula göre performans kaybı
fig, axes = plt.subplots(2, 3, figsize=(19, 10))

for ax, dataset in zip(axes.flat, DATASET_ORDER):

    subset = human_condition_performance_df.loc[
        human_condition_performance_df["dataset"] == dataset
    ]

    bars = ax.bar(
        subset["condition_normalized"],
        subset["accuracy_loss_pp"],
        color=DATASET_COLORS[dataset]
    )

    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)

    ax.axhline(0, color="#334155", linewidth=1)

    ax.set_title(DATASET_LABELS[dataset])
    ax.set_xlabel(CONDITION_PARAMETERS[dataset])
    ax.set_ylabel("Accuracy Loss (Percentage Points)")
    ax.tick_params(axis="x", rotation=25)
    ax.set_ylim(-110, 110)

fig.suptitle(
    "Performance Loss Relative to Reference Conditions",
    fontsize=18,
    fontweight="bold"
)

save_figure(fig, "13_reference_accuracy_loss")

# %% Original notebook cell 74
# 4. Normalize edilmiş performans
continuous_condition_df = (
    human_condition_performance_df
    .loc[~human_condition_performance_df["is_binary"]]
    .copy()
)

save_table(
    continuous_condition_df,
    "14_normalized_human_performance"
)


# Grafik 3 — Normalize edilmiş göreli performans
fig, ax = plt.subplots(figsize=(13, 7))

for dataset in DATASET_ORDER:

    if dataset == "power-equalisation":
        continue

    subset = continuous_condition_df.loc[
        continuous_condition_df["dataset"] == dataset
    ]

    ax.plot(
        subset["normalized_condition_rank"],
        subset["chance_adjusted_retention_pct"],
        marker="o",
        linewidth=2.3,
        markersize=6,
        color=DATASET_COLORS[dataset],
        label=DATASET_LABELS[dataset]
    )

ax.axhline(
    100,
    color="#334155",
    linestyle=":",
    label="Reference Performance"
)

ax.axhline(
    0,
    color="#DC2626",
    linestyle="--",
    label="Chance Level"
)

ax.set_xlim(-0.03, 1.03)
ax.set_xlabel("Normalized Condition Rank")
ax.set_ylabel("Chance-Adjusted Performance Retention (%)")
ax.set_title("Relative Human Performance Across Distortions")
ax.legend(loc="best")

save_figure(fig, "14_normalized_human_performance")


# 5. Ardışık koşullar arasındaki performans değişimi
condition_transition_df = human_condition_performance_df.copy()

condition_transition_df["previous_condition"] = (
    condition_transition_df
    .groupby("dataset", observed=True)["condition_normalized"]
    .shift()
)

condition_transition_df = (
    condition_transition_df
    .dropna(subset=["step_accuracy_change_pp"])
    .copy()
)

condition_transition_df["transition"] = (
    condition_transition_df["previous_condition"].astype(str)
    + " → "
    + condition_transition_df["condition_normalized"].astype(str)
)

condition_transition_df["step_loss_pp"] = (
    -condition_transition_df["step_accuracy_change_pp"]
)

condition_transition_df = condition_transition_df.sort_values(
    "step_loss_pp", ascending=False
)

print("\n3. EN BÜYÜK ARDIŞIK PERFORMANS KAYIPLARI")

display(
    condition_transition_df[[
        "dataset",
        "transition",
        "step_loss_pp"
    ]].head(10).round(4)
)

save_table(
    condition_transition_df,
    "15_condition_transitions"
)


# Grafik 4 — Ardışık koşul değişimleri
fig, axes = plt.subplots(2, 3, figsize=(20, 11))

for ax, dataset in zip(axes.flat, DATASET_ORDER):

    subset = (
        condition_transition_df
        .loc[condition_transition_df["dataset"] == dataset]
        .sort_values("condition_rank")
    )

    colors = np.where(
        subset["step_accuracy_change_pp"] < 0,
        "#DC2626",
        "#0D9488"
    )

    bars = ax.bar(
        subset["transition"],
        subset["step_accuracy_change_pp"],
        color=colors
    )

    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.axhline(0, color="#334155", linewidth=1)

    ax.set_title(DATASET_LABELS[dataset])
    ax.set_ylabel("Accuracy Change (Percentage Points)")
    ax.tick_params(axis="x", rotation=40)
    ax.set_ylim(-110, 110)

fig.suptitle(
    "Performance Changes Between Consecutive Conditions",
    fontsize=18,
    fontweight="bold"
)

save_figure(fig, "15_condition_transitions")

# %% Original notebook cell 75
# 6. Veri seti bazlı dayanıklılık özeti
robustness_records = []

for dataset in DATASET_ORDER:

    subset = human_condition_performance_df.loc[
        human_condition_performance_df["dataset"] == dataset
    ].sort_values("condition_rank")

    reference = subset.iloc[0]
    final = subset.iloc[-1]
    minimum = subset.loc[subset["accuracy_pct"].idxmin()]
    maximum = subset.loc[subset["accuracy_pct"].idxmax()]

    changes = subset["step_accuracy_change_pp"].dropna()
    losses = changes[changes < 0]

    robustness_records.append({
        "dataset": dataset,
        "reference_condition": reference["condition_normalized"],
        "reference_accuracy_pct": reference["accuracy_pct"],
        "final_condition": final["condition_normalized"],
        "final_accuracy_pct": final["accuracy_pct"],
        "total_loss_pp": final["accuracy_loss_pp"],
        "relative_loss_pct": final["relative_loss_pct"],
        "retained_performance_pct": final["retained_performance_pct"],
        "minimum_accuracy_pct": minimum["accuracy_pct"],
        "minimum_accuracy_condition": minimum["condition_normalized"],
        "maximum_accuracy_pct": maximum["accuracy_pct"],
        "maximum_accuracy_condition": maximum["condition_normalized"],
        "largest_step_loss_pp": (
            -losses.min() if not losses.empty else 0
        ),
        "increasing_steps": int((changes > 0).sum()),
        "decreasing_steps": int((changes < 0).sum()),
        "unchanged_steps": int((changes == 0).sum()),
        "monotonic_decrease": bool((changes <= 0).all())
    })

human_robustness_summary_df = pd.DataFrame(robustness_records)

print("\n4. İNSAN ALGISAL DAYANIKLILIK ÖZETİ")
display(human_robustness_summary_df.round(4))

save_table(
    human_robustness_summary_df,
    "16_human_robustness_summary"
)


# Grafik 5 — Referans ve son koşul karşılaştırması
fig, ax = plt.subplots(figsize=(13, 7))

x = np.arange(len(DATASET_ORDER))
width = 0.35

reference_bars = ax.bar(
    x - width / 2,
    human_robustness_summary_df["reference_accuracy_pct"],
    width,
    color=HUMAN_COLOR,
    label="Reference Condition"
)

final_bars = ax.bar(
    x + width / 2,
    human_robustness_summary_df["final_accuracy_pct"],
    width,
    color="#EA580C",
    label="Final Condition"
)

ax.bar_label(reference_bars, fmt="%.1f%%", padding=4)
ax.bar_label(final_bars, fmt="%.1f%%", padding=4)

ax.axhline(
    CHANCE_LEVEL,
    color="#DC2626",
    linestyle="--",
    label="Chance Level"
)

ax.set_xticks(x)
ax.set_xticklabels(
    [DATASET_LABELS[d] for d in DATASET_ORDER],
    rotation=15
)

ax.set_ylim(0, 112)
ax.set_ylabel("Human Accuracy (%)")
ax.set_title("Reference vs. Final Condition Accuracy")
ax.legend()

save_figure(fig, "16_reference_final_comparison")

# %% Original notebook cell 76
# 7. Power Equalisation özel analizi
power_comparison_df = (
    human_condition_performance_df
    .loc[
        human_condition_performance_df["dataset"]
        == "power-equalisation"
    ]
    .copy()
)

print("\n5. POWER EQUALISATION KARŞILAŞTIRMASI")

display(power_comparison_df[[
    "condition_normalized",
    "total_trials",
    "correct_trials",
    "accuracy_pct",
    "accuracy_loss_pp",
    "relative_loss_pct"
]].round(4))

save_table(
    power_comparison_df,
    "17_power_equalisation_comparison"
)


# Grafik 6 — Power Equalisation
fig, ax = plt.subplots(figsize=(8, 6))

bars = ax.bar(
    ["Original", "Power Equalised"],
    power_comparison_df["accuracy_pct"],
    color=["#2563EB", "#64748B"],
    width=0.5
)

ax.bar_label(bars, fmt="%.2f%%", padding=5)

ax.axhline(
    CHANCE_LEVEL,
    color="#DC2626",
    linestyle="--",
    label="Chance Level"
)

ax.set_ylim(0, 110)
ax.set_ylabel("Human Accuracy (%)")
ax.set_title("Effect of Power Spectrum Equalisation")
ax.legend()

save_figure(fig, "17_power_equalisation_comparison")


# 8. Sonuç tutarlılığı kontrolleri
assert len(human_condition_performance_df) == 41

assert (
    human_condition_performance_df["total_trials"].sum()
    == len(human_trials_df)
)

assert (
    human_condition_performance_df["correct_trials"].sum()
    == human_trials_df["is_correct"].sum()
)

assert human_condition_performance_df["is_reference"].sum() == 6

assert human_condition_performance_df["accuracy_pct"].between(
    0, 100
).all()

assert len(condition_transition_df) == 35

assert len(power_comparison_df) == 2

assert len(continuous_condition_df) == 39

# %% Original notebook cell 77
# 9. Genel araştırma bulguları
largest_drop = condition_transition_df.iloc[0]

print("\nVISUALLIMIT — Koşul Bazlı Performans Özeti")
print("=" * 60)

print("Doğrulanan deney koşulu:", len(condition_mapping_df))
print("Referans koşul sayısı:", 6)
print("Çok seviyeli veri seti:", 5)
print("İki koşullu veri seti:", 1)
print("İncelenen koşul geçişi:", len(condition_transition_df))

print("\nEn büyük ardışık performans kaybı:")

print(
    f"{DATASET_LABELS[largest_drop['dataset']]} | "
    f"{largest_drop['transition']} | "
    f"{largest_drop['step_loss_pp']:.2f} pp"
)

print(
    "\nMonoton azalan veri seti sayısı:",
    human_robustness_summary_df["monotonic_decrease"].sum()
)

print("\nKaydedilen analiz tablosu: 6")
print("Oluşturulan grafik: 6")
print("Kaydedilen grafik dosyası: 12 (PNG + SVG)")

print("\nBAŞARILI: Koşul bazlı insan performans analizi tamamlandı.")
