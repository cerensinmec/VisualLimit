# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 91
# VISUALLIMIT — Speed–Accuracy Relationship Analysis

# 1. Analiz ortamı ve deney protokolü

RT_UNIT = "seconds"
RT_LABEL = "Reaction Time (s)"
RESPONSE_DEADLINE = 1.5

sat_df = rt_analysis_df.copy()

sat_df["correct_numeric"] = sat_df["is_correct"].astype(int)

sat_df["no_response"] = (
    sat_df["object_response"].isna()
    | sat_df["object_response"]
        .astype(str).str.strip().str.lower()
        .isin(["na", "nan", "none", ""])
)

sat_df["deadline_exceeded"] = (
    sat_df["rt_valid"]
    & (sat_df["rt_clean"] > RESPONSE_DEADLINE)
)

sat_valid_df = sat_df.loc[
    sat_df["rt_valid"]
].copy()

sat_valid_df["log_rt"] = np.log(
    sat_valid_df["rt_clean"]
)

print("1. DENEY PROTOKOLÜ")
print("RT birimi:", RT_UNIT)
print("Yanıt süresi sınırı:", RESPONSE_DEADLINE, "s")
print("Geçerli RT:", len(sat_valid_df))
print("Yanıtsız deney:", sat_df["no_response"].sum())
print("Süre sınırını aşan kayıt:",
      sat_df["deadline_exceeded"].sum())


# 2. Eksik RT ve yanıtsız deney analizi

sat_df["rt_status"] = np.select(
    [
        sat_df["rt_missing"],
        sat_df["rt_invalid"]
    ],
    ["Missing", "Invalid"],
    default="Valid"
)

missing_rt_response_df = (
    sat_df.groupby(
        ["dataset", "rt_status", "no_response"],
        observed=True
    )
    .agg(
        total_trials=("is_correct", "size"),
        correct_trials=("is_correct", "sum"),
        accuracy_pct=("correct_numeric",
                      lambda x: x.mean() * 100)
    )
    .reset_index()
)

missing_rt_summary_df = (
    sat_df.groupby("dataset", observed=True)
    .agg(
        total_trials=("is_correct", "size"),
        missing_rt=("rt_missing", "sum"),
        no_response_count=("no_response", "sum"),
        deadline_exceeded=("deadline_exceeded", "sum"),
        overall_accuracy=("correct_numeric", "mean")
    )
    .reset_index()
)

answered_accuracy = (
    sat_df.loc[~sat_df["no_response"]]
    .groupby("dataset")["correct_numeric"]
    .mean()
)

missing_rt_summary_df["answered_accuracy_pct"] = (
    missing_rt_summary_df["dataset"]
    .map(answered_accuracy) * 100
)

missing_rt_summary_df["overall_accuracy_pct"] = (
    missing_rt_summary_df["overall_accuracy"] * 100
)

missing_rt_summary_df["no_response_pct"] = (
    missing_rt_summary_df["no_response_count"]
    / missing_rt_summary_df["total_trials"] * 100
)

missing_rt_summary_df["missing_rt_pct"] = (
    missing_rt_summary_df["missing_rt"]
    / missing_rt_summary_df["total_trials"] * 100
)

save_table(
    missing_rt_response_df,
    "36_sat_missing_rt_response"
)

save_table(
    missing_rt_summary_df,
    "37_sat_missing_rt_summary"
)

print("\n2. EKSİK RT VE YANITSIZ DENEYLER")
display(missing_rt_summary_df.round(4))

# %% Original notebook cell 92
# 3. Güvenli korelasyon hesaplama fonksiyonu

def calculate_sat_correlation(x, y):

    pair = pd.DataFrame({
        "x": x,
        "y": y
    }).replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    n = len(pair)

    if (
        n < 3
        or pair["x"].nunique() < 2
        or pair["y"].nunique() < 2
    ):
        return {
            "sample_count": n,
            "pearson_r": np.nan,
            "spearman_rho": np.nan
        }

    return {
        "sample_count": n,
        "pearson_r": stats.pearsonr(
            pair["x"], pair["y"]
        ).statistic,
        "spearman_rho": stats.spearmanr(
            pair["x"], pair["y"]
        ).statistic
    }


# 4. Deney kaydı düzeyinde korelasyon

correlation_records = []

correlation_records.append({
    "analysis_level": "Trial",
    "group": "Overall",
    **calculate_sat_correlation(
        sat_valid_df["rt_clean"],
        sat_valid_df["correct_numeric"]
    )
})

for dataset, subset in sat_valid_df.groupby(
    "dataset", observed=True
):

    correlation_records.append({
        "analysis_level": "Trial",
        "group": dataset,
        **calculate_sat_correlation(
            subset["rt_clean"],
            subset["correct_numeric"]
        )
    })

sat_correlation_df = pd.DataFrame(
    correlation_records
)

save_table(
    sat_correlation_df,
    "38_sat_trial_correlations"
)

print("\n3. DENEY KAYDI DÜZEYİNDE KORELASYON")
display(sat_correlation_df.round(4))

# %% Original notebook cell 93
# 5. Tepki süresi dilimlerine göre doğruluk

RT_BIN_COUNT = 10

sat_valid_df["rt_decile"] = (
    pd.qcut(
        sat_valid_df["rt_clean"],
        q=RT_BIN_COUNT,
        labels=False,
        duplicates="drop"
    ) + 1
)

def calculate_rt_bin_performance(frame, group_columns):

    result = (
        frame.groupby(group_columns, observed=True)
        .agg(
            total_trials=("correct_numeric", "size"),
            correct_trials=("correct_numeric", "sum"),
            accuracy=("correct_numeric", "mean"),
            min_rt=("rt_clean", "min"),
            max_rt=("rt_clean", "max"),
            median_rt=("rt_clean", "median"),
            mean_rt=("rt_clean", "mean")
        )
        .reset_index()
    )

    result["accuracy_pct"] = result["accuracy"] * 100

    return result


sat_decile_df = calculate_rt_bin_performance(
    sat_valid_df,
    ["rt_decile"]
)

# Her veri seti için ayrı RT dilimleri

sat_valid_df["dataset_rt_decile"] = (
    sat_valid_df.groupby(
        "dataset", observed=True
    )["rt_clean"]
    .transform(
        lambda x: pd.qcut(
            x,
            q=RT_BIN_COUNT,
            labels=False,
            duplicates="drop"
        ) + 1
    )
)

sat_dataset_decile_df = calculate_rt_bin_performance(
    sat_valid_df,
    ["dataset", "dataset_rt_decile"]
)

save_table(sat_decile_df, "39_sat_rt_deciles")

save_table(
    sat_dataset_decile_df,
    "40_sat_dataset_deciles"
)

print("\n4. TEPKİ SÜRESİ DİLİMLERİ")
display(sat_decile_df.round(4))

# %% Original notebook cell 94
# 6. Koşul bazlı hız–doğruluk ilişkisi

sat_condition_df = (
    human_condition_performance_df[[
        "dataset",
        "condition_normalized",
        "condition_rank",
        "total_trials",
        "accuracy_pct"
    ]]
    .merge(
        rt_condition_df[[
            "dataset",
            "condition_normalized",
            "valid_rt_count",
            "median_rt",
            "mean_rt"
        ]],
        on=["dataset", "condition_normalized"],
        validate="one_to_one"
    )
)

sat_condition_df["valid_rt_coverage_pct"] = (
    sat_condition_df["valid_rt_count"]
    / sat_condition_df["total_trials"] * 100
)

condition_correlations = []

for dataset, subset in sat_condition_df.groupby(
    "dataset", observed=True
):

    condition_correlations.append({
        "dataset": dataset,
        **calculate_sat_correlation(
            subset["median_rt"],
            subset["accuracy_pct"]
        )
    })

sat_condition_correlation_df = pd.DataFrame(
    condition_correlations
)

save_table(
    sat_condition_df,
    "41_sat_condition_performance"
)

save_table(
    sat_condition_correlation_df,
    "42_sat_condition_correlations"
)

print("\n5. KOŞUL BAZLI KORELASYONLAR")
display(sat_condition_correlation_df.round(4))


# 7. Kategori bazlı hız–doğruluk ilişkisi

sat_category_df = (
    category_performance_df[[
        "category",
        "total_trials",
        "accuracy_pct"
    ]]
    .merge(
        rt_category_df[[
            "category",
            "valid_rt_count",
            "median_rt",
            "mean_rt"
        ]],
        on="category",
        validate="one_to_one"
    )
)

sat_category_correlation_df = pd.DataFrame([{
    "analysis_level": "Category",
    **calculate_sat_correlation(
        sat_category_df["median_rt"],
        sat_category_df["accuracy_pct"]
    )
}])

save_table(
    sat_category_df,
    "43_sat_category_performance"
)

save_table(
    sat_category_correlation_df,
    "44_sat_category_correlation"
)

print("\n6. KATEGORİ BAZLI KORELASYON")
display(sat_category_correlation_df.round(4))

# %% Original notebook cell 95
# 8. Katılımcı içi hız–doğruluk ilişkisi

participant_keys = ["dataset", "subj"]

participant_records = []

for (dataset, subject), subset in sat_valid_df.groupby(
    participant_keys, observed=True
):

    participant_records.append({
        "dataset": dataset,
        "subj": subject,
        "valid_trials": len(subset),
        "accuracy_pct": (
            subset["correct_numeric"].mean() * 100
        ),
        "median_rt": subset["rt_clean"].median(),
        **calculate_sat_correlation(
            subset["rt_clean"],
            subset["correct_numeric"]
        )
    })

sat_participant_df = pd.DataFrame(
    participant_records
)

# Katılımcı ve veri seti ortalamasından arındırma

participant_groups = sat_valid_df.groupby(
    participant_keys, observed=True
)

sat_valid_df["rt_centered"] = (
    sat_valid_df["rt_clean"]
    - participant_groups["rt_clean"].transform("mean")
)

sat_valid_df["accuracy_centered"] = (
    sat_valid_df["correct_numeric"]
    - participant_groups["correct_numeric"]
        .transform("mean")
)

within_participant_result = calculate_sat_correlation(
    sat_valid_df["rt_centered"],
    sat_valid_df["accuracy_centered"]
)

# Katılımcı ve koşul etkilerini birlikte arındırma

condition_groups = sat_valid_df.groupby(
    participant_keys + ["condition_normalized"],
    observed=True
)

sat_valid_df["rt_condition_centered"] = (
    sat_valid_df["rt_clean"]
    - condition_groups["rt_clean"].transform("mean")
)

sat_valid_df["accuracy_condition_centered"] = (
    sat_valid_df["correct_numeric"]
    - condition_groups["correct_numeric"]
        .transform("mean")
)

within_condition_result = calculate_sat_correlation(
    sat_valid_df["rt_condition_centered"],
    sat_valid_df["accuracy_condition_centered"]
)

sat_within_participant_df = pd.DataFrame([
    {
        "analysis": "Within Participant and Dataset",
        **within_participant_result
    },
    {
        "analysis": "Within Participant, Dataset and Condition",
        **within_condition_result
    }
])

save_table(
    sat_participant_df,
    "45_sat_participant_correlations"
)

save_table(
    sat_within_participant_df,
    "46_sat_within_participant"
)

print("\n7. KATILIMCI İÇİ KORELASYONLAR")
display(sat_within_participant_df.round(4))

# %% Original notebook cell 96
# 9. Aykırı değer duyarlılık analizi

sensitivity_records = []

analysis_groups = [
    ("Overall", sat_valid_df)
] + list(
    sat_valid_df.groupby("dataset", observed=True)
)

for group, subset in analysis_groups:

    variants = {
        "All Valid RT": subset,
        "Without IQR Outliers": subset.loc[
            ~subset["rt_outlier"]
        ],
        "Log-transformed RT": subset,
        "Within Nominal Deadline": subset.loc[
            ~subset["deadline_exceeded"]
        ]
    }

    for variant, frame in variants.items():

        rt_column = (
            "log_rt"
            if variant == "Log-transformed RT"
            else "rt_clean"
        )

        sensitivity_records.append({
            "group": group,
            "variant": variant,
            **calculate_sat_correlation(
                frame[rt_column],
                frame["correct_numeric"]
            )
        })

sat_sensitivity_df = pd.DataFrame(
    sensitivity_records
)

save_table(
    sat_sensitivity_df,
    "47_sat_sensitivity"
)

print("\n8. KORELASYON DUYARLILIK ANALİZİ")
display(sat_sensitivity_df.round(4))


# Grafik 34 — Genel hız–doğruluk eğrisi

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    sat_decile_df["median_rt"],
    sat_decile_df["accuracy_pct"],
    marker="o",
    linewidth=2.5,
    color=HUMAN_COLOR
)

for _, row in sat_decile_df.iterrows():

    ax.annotate(
        f"{row['accuracy_pct']:.1f}%",
        (row["median_rt"], row["accuracy_pct"]),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center"
    )

ax.axhline(
    CHANCE_LEVEL,
    color="#DC2626",
    linestyle="--",
    label="Chance Level"
)

ax.set_xlabel("Median Reaction Time (s)")
ax.set_ylabel("Human Accuracy (%)")
ax.set_ylim(0, 110)
ax.set_title("Human Speed–Accuracy Relationship")
ax.legend()

save_figure(fig, "34_sat_overall_curve")


# Grafik 35 — Veri seti bazlı hız–doğruluk eğrileri

fig, axes = plt.subplots(
    2, 3, figsize=(19, 10),
    sharex=True, sharey=True
)

for ax, dataset in zip(axes.flat, DATASET_ORDER):

    subset = sat_dataset_decile_df.loc[
        sat_dataset_decile_df["dataset"] == dataset
    ].sort_values("dataset_rt_decile")

    ax.plot(
        subset["median_rt"],
        subset["accuracy_pct"],
        marker="o",
        linewidth=2.3,
        color=DATASET_COLORS[dataset]
    )

    ax.axhline(
        CHANCE_LEVEL,
        color="#DC2626",
        linestyle="--"
    )

    ax.set_title(DATASET_LABELS[dataset])
    ax.set_xlabel("Median Reaction Time (s)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)

fig.suptitle(
    "Speed–Accuracy Relationship Across Distortions",
    fontsize=19,
    fontweight="bold"
)

save_figure(fig, "35_sat_dataset_curves")


# Grafik 36 — Veri seti korelasyonları

plot_df = sat_correlation_df.set_index(
    "group"
).reindex(["Overall"] + DATASET_ORDER)

fig, ax = plt.subplots(figsize=(13, 7))

x = np.arange(len(plot_df))
width = .35

pearson_bars = ax.bar(
    x - width / 2,
    plot_df["pearson_r"],
    width,
    color=HUMAN_COLOR,
    label="Pearson r"
)

spearman_bars = ax.bar(
    x + width / 2,
    plot_df["spearman_rho"],
    width,
    color="#EA580C",
    label="Spearman rho"
)

ax.bar_label(pearson_bars, fmt="%.3f", padding=3)
ax.bar_label(spearman_bars, fmt="%.3f", padding=3)

ax.axhline(0, color="#334155", linewidth=1)

ax.set_xticks(x)
ax.set_xticklabels(
    ["Overall"] + [DATASET_LABELS[d] for d in DATASET_ORDER],
    rotation=20
)

ax.set_ylim(-1.1, 1.1)
ax.set_ylabel("Correlation Coefficient")
ax.set_title("Trial-Level Speed–Accuracy Correlations")
ax.legend()

save_figure(fig, "36_sat_correlations")


# Grafik 37 — Koşul bazlı hız–doğruluk ilişkisi

fig, axes = plt.subplots(
    2, 3, figsize=(20, 11),
    sharex=True, sharey=True
)

for ax, dataset in zip(axes.flat, DATASET_ORDER):

    subset = sat_condition_df.loc[
        sat_condition_df["dataset"] == dataset
    ].sort_values("condition_rank")

    ax.plot(
        subset["median_rt"],
        subset["accuracy_pct"],
        marker="o",
        linewidth=1.8,
        color=DATASET_COLORS[dataset]
    )

    for _, row in subset.iterrows():

        ax.annotate(
            row["condition_normalized"],
            (row["median_rt"], row["accuracy_pct"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9
        )

    ax.axhline(
        CHANCE_LEVEL,
        color="#DC2626",
        linestyle="--"
    )

    ax.set_title(DATASET_LABELS[dataset])
    ax.set_xlabel("Median Reaction Time (s)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)

fig.suptitle(
    "Condition-Level Speed–Accuracy Trajectories",
    fontsize=19,
    fontweight="bold"
)

save_figure(fig, "37_sat_condition_trajectories")


# Grafik 38 — Kategori bazlı hız–doğruluk ilişkisi

fig, ax = plt.subplots(figsize=(12, 8))

sns.regplot(
    data=sat_category_df,
    x="median_rt",
    y="accuracy_pct",
    ci=None,
    scatter_kws={"s": 90, "alpha": .85},
    line_kws={"linestyle": "--"},
    color=HUMAN_COLOR,
    ax=ax
)

for _, row in sat_category_df.iterrows():

    ax.annotate(
        row["category"],
        (row["median_rt"], row["accuracy_pct"]),
        xytext=(6, 5),
        textcoords="offset points",
        fontsize=9
    )

ax.set_xlabel("Median Reaction Time (s)")
ax.set_ylabel("Accuracy (%)")
ax.set_title("Speed–Accuracy Relationship by Object Category")
ax.margins(x=.12, y=.15)

save_figure(fig, "38_sat_category_scatter")


# Grafik 39 — Katılımcı bazlı korelasyon dağılımı

fig, ax = plt.subplots(figsize=(13, 7))

plot_df = sat_participant_df.copy()

plot_df["dataset_label"] = (
    plot_df["dataset"].map(DATASET_LABELS)
)

sns.boxplot(
    data=plot_df,
    x="dataset_label",
    y="pearson_r",
    order=[DATASET_LABELS[d] for d in DATASET_ORDER],
    color="#BFDBFE",
    ax=ax
)

sns.stripplot(
    data=plot_df,
    x="dataset_label",
    y="pearson_r",
    order=[DATASET_LABELS[d] for d in DATASET_ORDER],
    color=HUMAN_COLOR,
    size=6,
    jitter=False,
    ax=ax
)

ax.axhline(0, color="#334155", linestyle="--")

ax.set_xlabel("Distortion Type")
ax.set_ylabel("Participant Pearson r")
ax.set_title("Individual Differences in Speed–Accuracy Relationship")
ax.tick_params(axis="x", rotation=20)

save_figure(fig, "39_sat_participant_correlations")


# Grafik 40 — Toplu ve katılımcı içi korelasyon

comparison_df = pd.concat([
    sat_correlation_df.loc[
        sat_correlation_df["group"] == "Overall",
        ["pearson_r", "spearman_rho"]
    ].assign(analysis="Pooled Trials"),

    sat_within_participant_df[[
        "analysis",
        "pearson_r",
        "spearman_rho"
    ]]
], ignore_index=True)

fig, ax = plt.subplots(figsize=(12, 6))

bars = ax.barh(
    comparison_df["analysis"],
    comparison_df["pearson_r"],
    color=HUMAN_COLOR
)

ax.bar_label(bars, fmt="%.4f", padding=4)
ax.axvline(0, color="#334155", linewidth=1)

ax.set_xlim(-1.1, 1.1)
ax.set_xlabel("Pearson Correlation")
ax.set_title("Pooled vs. Within-Participant Relationships")

save_figure(fig, "40_sat_within_participant")


# Grafik 41 — Duyarlılık analizi

plot_df = sat_sensitivity_df.loc[
    sat_sensitivity_df["group"] == "Overall"
]

fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.barh(
    plot_df["variant"],
    plot_df["pearson_r"],
    color="#0D9488"
)

ax.bar_label(bars, fmt="%.4f", padding=4)
ax.axvline(0, color="#334155", linewidth=1)

ax.set_xlim(-1.1, 1.1)
ax.set_xlabel("Pearson Correlation")
ax.set_title("Sensitivity of Speed–Accuracy Correlations")

save_figure(fig, "41_sat_sensitivity")


# Grafik 42 — Yanıtsız ve eksik RT kayıtları

plot_df = missing_rt_summary_df.set_index(
    "dataset"
).reindex(DATASET_ORDER)

fig, ax = plt.subplots(figsize=(13, 6))

x = np.arange(len(DATASET_ORDER))
width = .35

bars1 = ax.bar(
    x - width / 2,
    plot_df["missing_rt"],
    width,
    color="#64748B",
    label="Missing RT"
)

bars2 = ax.bar(
    x + width / 2,
    plot_df["no_response_count"],
    width,
    color="#EA580C",
    label="No Response"
)

ax.bar_label(bars1, padding=3)
ax.bar_label(bars2, padding=3)

ax.set_xticks(x)
ax.set_xticklabels(
    [DATASET_LABELS[d] for d in DATASET_ORDER],
    rotation=20
)

ax.set_ylabel("Trial Count")
ax.set_title("Missing Reaction Times and Unanswered Trials")
ax.legend()

save_figure(fig, "42_sat_missing_responses")

# %% Original notebook cell 97
# 10. Sonuç tutarlılığı kontrolleri

assert len(sat_df) == len(human_trials_df)

assert (
    sat_df["is_correct"].sum()
    == human_trials_df["is_correct"].sum()
)

assert len(sat_condition_df) == 41
assert len(sat_category_df) == 16

assert (
    sat_decile_df["total_trials"].sum()
    == len(sat_valid_df)
)

assert (
    sat_dataset_decile_df["total_trials"].sum()
    == len(sat_valid_df)
)

assert (
    sat_participant_df["valid_trials"].sum()
    == len(sat_valid_df)
)

assert (
    missing_rt_response_df["total_trials"].sum()
    == len(sat_df)
)

assert sat_decile_df["accuracy_pct"].between(
    0, 100
).all()

for frame in [
    sat_correlation_df,
    sat_condition_correlation_df,
    sat_participant_df,
    sat_within_participant_df,
    sat_sensitivity_df
]:

    for column in ["pearson_r", "spearman_rho"]:

        assert frame[column].dropna().between(
            -1.000001, 1.000001
        ).all()


# 11. Genel araştırma özeti

overall_sat = sat_correlation_df.iloc[0]

fastest_decile = sat_decile_df.iloc[0]
slowest_decile = sat_decile_df.iloc[-1]

print("\nVISUALLIMIT — Hız–Doğruluk Analiz Özeti")
print("=" * 60)

print("Toplam deney:", len(sat_df))
print("Geçerli RT:", len(sat_valid_df))
print("RT birimi:", RT_UNIT)
print("Yanıtsız deney:", sat_df["no_response"].sum())

print("\nGenel Pearson r:",
      round(overall_sat["pearson_r"], 4))

print("Genel Spearman rho:",
      round(overall_sat["spearman_rho"], 4))

print("\nEn hızlı RT dilimi doğruluğu:",
      round(fastest_decile["accuracy_pct"], 2))

print("En yavaş RT dilimi doğruluğu:",
      round(slowest_decile["accuracy_pct"], 2))

print("\nKatılımcı-veri seti kombinasyonu:",
      len(sat_participant_df))

print("Benzersiz katılımcı etiketi:",
      sat_df["subj"].nunique())

print("Katılımcı içi Pearson:",
      round(within_participant_result["pearson_r"], 4))

print("Katılımcı ve koşul içi Pearson:",
      round(within_condition_result["pearson_r"], 4))

print("\nKaydedilen analiz tablosu: 12")
print("Oluşturulan grafik: 9")
print("Kaydedilen grafik dosyası: 18 (PNG + SVG)")

print("\nBAŞARILI: Hız–doğruluk analizi tamamlandı.")
