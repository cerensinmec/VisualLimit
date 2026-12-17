# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 85
# VISUALLIMIT — Human Reaction Time Analysis

# 1. Tepki süresi veri kalitesi ve birim incelemesi

rt_analysis_df = human_trials_df.copy()

rt_analysis_df["rt_numeric"] = pd.to_numeric(
    rt_analysis_df["rt"], errors="coerce"
)

rt_analysis_df["rt_missing"] = rt_analysis_df["rt"].isna()

rt_analysis_df["rt_valid"] = (
    np.isfinite(rt_analysis_df["rt_numeric"])
    & (rt_analysis_df["rt_numeric"] > 0)
)

rt_analysis_df["rt_invalid"] = (
    ~rt_analysis_df["rt_missing"]
    & ~rt_analysis_df["rt_valid"]
)

raw_rt = rt_analysis_df.loc[
    rt_analysis_df["rt_valid"], "rt_numeric"
]

print("1. TEPKİ SÜRESİ BİRİM İNCELEMESİ")
print("Orijinal RT örnekleri:", raw_rt.head(10).tolist())

display(
    raw_rt.describe(
        percentiles=[.01, .05, .25, .50, .75, .95, .99]
    ).to_frame("raw_rt")
)

# Birim kesinleşene kadar orijinal ölçeği koruyoruz.
# Kaynak dokümantasyon doğrulandıktan sonra güncellenecek.
RT_UNIT = "seconds"
RT_LABEL = f"Reaction Time ({RT_UNIT})"

rt_analysis_df["rt_clean"] = (
    rt_analysis_df["rt_numeric"]
    .where(rt_analysis_df["rt_valid"])
)

rt_analysis_df["response_status"] = np.where(
    rt_analysis_df["is_correct"],
    "Correct",
    "Incorrect"
)

# 2. Veri kalitesi raporu

rt_quality_df = (
    rt_analysis_df
    .groupby("dataset", observed=True)
    .agg(
        total_trials=("rt", "size"),
        missing_rt=("rt_missing", "sum"),
        invalid_rt=("rt_invalid", "sum"),
        valid_rt=("rt_valid", "sum")
    )
    .reindex(DATASET_ORDER)
    .reset_index()
)

rt_quality_df["missing_pct"] = (
    rt_quality_df["missing_rt"]
    / rt_quality_df["total_trials"] * 100
)

rt_quality_df["valid_pct"] = (
    rt_quality_df["valid_rt"]
    / rt_quality_df["total_trials"] * 100
)

print("\n2. TEPKİ SÜRESİ VERİ KALİTESİ")
display(rt_quality_df.round(4))

save_table(rt_quality_df, "25_rt_quality_report")

# %% Original notebook cell 86
# 3. Aykırı değer analizi — IQR yöntemi

rt_bounds_df = (
    rt_analysis_df
    .groupby("dataset", observed=True)["rt_clean"]
    .agg(
        q1=lambda x: x.quantile(.25),
        q3=lambda x: x.quantile(.75)
    )
    .reset_index()
)

rt_bounds_df["iqr"] = (
    rt_bounds_df["q3"] - rt_bounds_df["q1"]
)

rt_bounds_df["lower_bound"] = (
    rt_bounds_df["q1"] - 1.5 * rt_bounds_df["iqr"]
).clip(lower=0)

rt_bounds_df["upper_bound"] = (
    rt_bounds_df["q3"] + 1.5 * rt_bounds_df["iqr"]
)

rt_analysis_df = rt_analysis_df.merge(
    rt_bounds_df,
    on="dataset",
    validate="many_to_one"
)

rt_analysis_df["rt_outlier"] = (
    rt_analysis_df["rt_valid"]
    & (
        (rt_analysis_df["rt_clean"]
         < rt_analysis_df["lower_bound"])
        |
        (rt_analysis_df["rt_clean"]
         > rt_analysis_df["upper_bound"])
    )
)

rt_analysis_df["rt_without_outliers"] = (
    rt_analysis_df["rt_clean"]
    .where(~rt_analysis_df["rt_outlier"])
)

rt_outlier_df = (
    rt_analysis_df
    .groupby("dataset", observed=True)
    .agg(
        valid_rt=("rt_valid", "sum"),
        outlier_count=("rt_outlier", "sum")
    )
    .reset_index()
    .merge(
        rt_bounds_df,
        on="dataset",
        validate="one_to_one"
    )
)

rt_outlier_df["outlier_pct"] = (
    rt_outlier_df["outlier_count"]
    / rt_outlier_df["valid_rt"] * 100
)

print("\n3. AYKIRI DEĞER ANALİZİ")
display(rt_outlier_df.round(4))

save_table(rt_outlier_df, "26_rt_outlier_report")

# %% Original notebook cell 87
# 4. Tekrar kullanılabilir istatistik fonksiyonu

def calculate_rt_statistics(frame, group_columns):

    result = (
        frame.groupby(group_columns, observed=True)
        .agg(
            total_trials=("rt", "size"),
            valid_rt_count=("rt_clean", "count"),
            missing_rt_count=("rt_missing", "sum"),
            invalid_rt_count=("rt_invalid", "sum"),
            outlier_count=("rt_outlier", "sum"),
            mean_rt=("rt_clean", "mean"),
            median_rt=("rt_clean", "median"),
            std_rt=("rt_clean", "std"),
            min_rt=("rt_clean", "min"),
            max_rt=("rt_clean", "max"),
            q1_rt=("rt_clean", lambda x: x.quantile(.25)),
            q3_rt=("rt_clean", lambda x: x.quantile(.75)),
            p05_rt=("rt_clean", lambda x: x.quantile(.05)),
            p95_rt=("rt_clean", lambda x: x.quantile(.95)),
            skewness=("rt_clean", "skew"),
            mean_without_outliers=(
                "rt_without_outliers", "mean"
            ),
            median_without_outliers=(
                "rt_without_outliers", "median"
            )
        )
        .reset_index()
    )

    result["iqr_rt"] = result["q3_rt"] - result["q1_rt"]

    result["cv_pct"] = (
        result["std_rt"]
        / result["mean_rt"].replace(0, np.nan) * 100
    )

    result["mean_sensitivity_pct"] = (
        (
            result["mean_rt"]
            - result["mean_without_outliers"]
        )
        / result["mean_rt"].replace(0, np.nan) * 100
    )

    result["median_sensitivity_pct"] = (
        (
            result["median_rt"]
            - result["median_without_outliers"]
        )
        / result["median_rt"].replace(0, np.nan) * 100
    )

    return result


# 5. Genel ve gruplandırılmış RT istatistikleri

rt_analysis_df["overall_group"] = "All Trials"

rt_overall_df = calculate_rt_statistics(
    rt_analysis_df, ["overall_group"]
)

rt_dataset_df = calculate_rt_statistics(
    rt_analysis_df, ["dataset"]
)

rt_condition_df = calculate_rt_statistics(
    rt_analysis_df,
    ["dataset", "condition_normalized"]
).merge(
    condition_mapping_df,
    on=["dataset", "condition_normalized"],
    validate="one_to_one"
).sort_values(["dataset", "condition_rank"])

rt_category_df = calculate_rt_statistics(
    rt_analysis_df, ["category"]
).sort_values("median_rt")

rt_response_df = calculate_rt_statistics(
    rt_analysis_df, ["response_status"]
)

rt_dataset_response_df = calculate_rt_statistics(
    rt_analysis_df,
    ["dataset", "response_status"]
)

rt_condition_response_df = calculate_rt_statistics(
    rt_analysis_df,
    ["dataset", "condition_normalized", "response_status"]
).merge(
    condition_mapping_df,
    on=["dataset", "condition_normalized"],
    validate="many_to_one"
).sort_values(
    ["dataset", "condition_rank", "response_status"]
)

rt_tables = {
    "27_rt_overall_statistics": rt_overall_df,
    "28_rt_dataset_statistics": rt_dataset_df,
    "29_rt_condition_statistics": rt_condition_df,
    "30_rt_category_statistics": rt_category_df,
    "31_rt_response_statistics": rt_response_df,
    "32_rt_dataset_response_statistics": rt_dataset_response_df,
    "33_rt_condition_response_statistics": rt_condition_response_df
}

for filename, frame in rt_tables.items():
    save_table(frame, filename)

display_columns = [
    "valid_rt_count",
    "mean_rt",
    "median_rt",
    "std_rt",
    "iqr_rt",
    "skewness",
    "outlier_count"
]

print("\n4. GENEL TEPKİ SÜRESİ İSTATİSTİKLERİ")
display(rt_overall_df[display_columns].round(4))

print("\n5. VERİ SETİ BAZLI TEPKİ SÜRELERİ")
display(
    rt_dataset_df[
        ["dataset"] + display_columns
    ].round(4)
)

print("\n6. KOŞUL BAZLI TEPKİ SÜRELERİ")
display(
    rt_condition_df[
        ["dataset", "condition_normalized"]
        + display_columns
    ].round(4)
)

print("\n7. KATEGORİ BAZLI TEPKİ SÜRELERİ")
display(
    rt_category_df[
        ["category"] + display_columns
    ].round(4)
)

print("\n8. DOĞRU VE YANLIŞ YANITLAR")
display(
    rt_response_df[
        ["response_status"] + display_columns
    ].round(4)
)

# %% Original notebook cell 88
# 6. Aykırı değerlere karşı duyarlılık analizi

rt_sensitivity_df = rt_dataset_df[[
    "dataset",
    "valid_rt_count",
    "outlier_count",
    "mean_rt",
    "mean_without_outliers",
    "median_rt",
    "median_without_outliers",
    "mean_sensitivity_pct",
    "median_sensitivity_pct"
]].copy()

save_table(
    rt_sensitivity_df,
    "34_rt_sensitivity_analysis"
)

print("\n9. AYKIRI DEĞER DUYARLILIK ANALİZİ")
display(rt_sensitivity_df.round(4))


# 7. Grafikler için geçerli RT kayıtları

valid_rt_df = rt_analysis_df.loc[
    rt_analysis_df["rt_valid"]
].copy()

valid_rt_df["dataset_label"] = (
    valid_rt_df["dataset"].map(DATASET_LABELS)
)

dataset_plot_order = [
    DATASET_LABELS[d] for d in DATASET_ORDER
]


# Grafik 25 — Genel RT dağılımı

fig, ax = plt.subplots(figsize=(12, 6))

sns.histplot(
    data=valid_rt_df,
    x="rt_clean",
    bins=60,
    kde=True,
    color=HUMAN_COLOR,
    ax=ax
)

ax.axvline(
    valid_rt_df["rt_clean"].mean(),
    color="#EA580C",
    linestyle="--",
    label="Mean"
)

ax.axvline(
    valid_rt_df["rt_clean"].median(),
    color="#0D9488",
    linestyle="--",
    label="Median"
)

ax.set_xlabel(RT_LABEL)
ax.set_ylabel("Trial Count")
ax.set_title("Overall Human Reaction Time Distribution")
ax.legend()

save_figure(fig, "25_rt_distribution")


# Grafik 26 — Veri seti bazlı dağılım

fig, ax = plt.subplots(figsize=(13, 7))

sns.boxplot(
    data=valid_rt_df,
    x="dataset_label",
    y="rt_clean",
    hue="dataset_label",
    order=dataset_plot_order,
    palette=[
        DATASET_COLORS[d] for d in DATASET_ORDER
    ],
    legend=False,
    showfliers=True,
    ax=ax
)

ax.set_xlabel("Distortion Type")
ax.set_ylabel(RT_LABEL)
ax.set_title("Reaction Time Distribution Across Distortions")
ax.tick_params(axis="x", rotation=20)

save_figure(fig, "26_rt_dataset_boxplot")


# Grafik 27 — Koşul bazlı medyan RT

fig, axes = plt.subplots(2, 3, figsize=(20, 11))

for ax, dataset in zip(axes.flat, DATASET_ORDER):

    subset = rt_condition_df.loc[
        rt_condition_df["dataset"] == dataset
    ].sort_values("condition_rank")

    x = subset["condition_rank"].to_numpy()
    y = subset["median_rt"].to_numpy()

    if dataset == "power-equalisation":

        ax.bar(
            x, y,
            color=DATASET_COLORS[dataset],
            width=.5
        )

    else:

        ax.plot(
            x, y,
            marker="o",
            linewidth=2.3,
            color=DATASET_COLORS[dataset]
        )

    ax.fill_between(
        x,
        subset["q1_rt"].to_numpy(),
        subset["q3_rt"].to_numpy(),
        color=DATASET_COLORS[dataset],
        alpha=.15,
        label="Interquartile Range"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(subset["condition_normalized"])
    ax.set_title(DATASET_LABELS[dataset])
    ax.set_xlabel(CONDITION_PARAMETERS[dataset])
    ax.set_ylabel(RT_LABEL)
    ax.legend()

fig.suptitle(
    "Median Reaction Time Across Distortion Conditions",
    fontsize=19,
    fontweight="bold"
)

save_figure(fig, "27_rt_condition_curves")


# Grafik 28 — Kategori bazlı medyan RT

plot_df = rt_category_df.sort_values(
    "median_rt", ascending=False
)

fig, ax = plt.subplots(figsize=(12, 8))

bars = ax.barh(
    plot_df["category"],
    plot_df["median_rt"],
    color=HUMAN_COLOR
)

ax.bar_label(bars, fmt="%.3g", padding=4)

ax.set_xlim(
    0, plot_df["median_rt"].max() * 1.15
)

ax.set_xlabel(RT_LABEL)
ax.set_ylabel("Object Category")
ax.set_title("Median Reaction Time by Object Category")

save_figure(fig, "28_rt_category_comparison")


# Grafik 29 — Doğru ve yanlış yanıt süreleri

RESPONSE_COLORS = {
    "Correct": "#0D9488",
    "Incorrect": "#DC2626"
}

fig, ax = plt.subplots(figsize=(9, 7))

sns.violinplot(
    data=valid_rt_df,
    x="response_status",
    y="rt_clean",
    hue="response_status",
    order=["Correct", "Incorrect"],
    palette=RESPONSE_COLORS,
    inner="quartile",
    cut=0,
    legend=False,
    ax=ax
)

ax.set_xlabel("Response Status")
ax.set_ylabel(RT_LABEL)
ax.set_title("Reaction Time: Correct vs. Incorrect Responses")

save_figure(fig, "29_rt_correct_incorrect")


# Grafik 30 — Veri setlerine göre doğru/yanlış yanıt süreleri

plot_df = rt_dataset_response_df.copy()

plot_df["dataset_label"] = (
    plot_df["dataset"].map(DATASET_LABELS)
)

fig, ax = plt.subplots(figsize=(14, 7))

sns.barplot(
    data=plot_df,
    x="dataset_label",
    y="median_rt",
    hue="response_status",
    order=dataset_plot_order,
    hue_order=["Correct", "Incorrect"],
    palette=RESPONSE_COLORS,
    errorbar=None,
    ax=ax
)

ax.set_xlabel("Distortion Type")
ax.set_ylabel(RT_LABEL)
ax.set_title("Median Reaction Time by Distortion and Response")
ax.tick_params(axis="x", rotation=20)
ax.legend(title="Response")

save_figure(fig, "30_rt_dataset_response")


# Grafik 31 — Eksik ve geçersiz RT dağılımı

fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(DATASET_ORDER))
width = .35

missing_bars = ax.bar(
    x - width / 2,
    rt_quality_df["missing_rt"],
    width,
    color="#64748B",
    label="Missing"
)

invalid_bars = ax.bar(
    x + width / 2,
    rt_quality_df["invalid_rt"],
    width,
    color="#DC2626",
    label="Invalid"
)

ax.bar_label(missing_bars, padding=3)
ax.bar_label(invalid_bars, padding=3)

ax.set_xticks(x)
ax.set_xticklabels(dataset_plot_order, rotation=20)
ax.set_ylabel("Trial Count")
ax.set_title("Missing and Invalid Reaction Time Records")
ax.legend()

save_figure(fig, "31_rt_missing_invalid")


# Grafik 32 — Aykırı değer oranları

plot_df = rt_outlier_df.set_index(
    "dataset"
).reindex(DATASET_ORDER)

fig, ax = plt.subplots(figsize=(12, 6))

bars = ax.bar(
    dataset_plot_order,
    plot_df["outlier_pct"],
    color=[DATASET_COLORS[d] for d in DATASET_ORDER]
)

ax.bar_label(bars, fmt="%.2f%%", padding=4)

ax.set_ylim(
    0, max(1, plot_df["outlier_pct"].max() * 1.2)
)

ax.set_ylabel("Outlier Rate (%)")
ax.set_title("Reaction Time Outlier Rates by Distortion")
ax.tick_params(axis="x", rotation=20)

save_figure(fig, "32_rt_outlier_rates")


# Grafik 33 — Aykırı değer duyarlılığı

plot_df = rt_sensitivity_df.set_index(
    "dataset"
).reindex(DATASET_ORDER)

fig, ax = plt.subplots(figsize=(13, 7))

x = np.arange(len(DATASET_ORDER))
width = .35

ax.bar(
    x - width / 2,
    plot_df["mean_sensitivity_pct"],
    width,
    color="#EA580C",
    label="Mean Sensitivity"
)

ax.bar(
    x + width / 2,
    plot_df["median_sensitivity_pct"],
    width,
    color="#0D9488",
    label="Median Sensitivity"
)

ax.axhline(0, color="#334155", linewidth=1)

ax.set_xticks(x)
ax.set_xticklabels(dataset_plot_order, rotation=20)
ax.set_ylabel("Relative Change (%)")
ax.set_title("Sensitivity of RT Statistics to Outlier Exclusion")
ax.legend()

save_figure(fig, "33_rt_sensitivity")

# %% Original notebook cell 89
# 8. Analiz tablosunu kaydet

save_table(
    rt_analysis_df,
    "35_rt_trial_level_analysis"
)


# 9. Sonuç tutarlılığı kontrolleri

assert len(rt_analysis_df) == len(human_trials_df)

assert (
    rt_analysis_df["is_correct"].sum()
    == human_trials_df["is_correct"].sum()
)

assert (
    rt_analysis_df["rt_missing"].sum()
    + rt_analysis_df["rt_invalid"].sum()
    + rt_analysis_df["rt_valid"].sum()
    == len(human_trials_df)
)

assert (
    rt_analysis_df["rt_outlier"].sum()
    <= rt_analysis_df["rt_valid"].sum()
)

assert len(rt_dataset_df) == 6
assert len(rt_condition_df) == 41
assert len(rt_category_df) == 16

assert valid_rt_df["rt_clean"].gt(0).all()

for frame in rt_tables.values():
    assert frame["total_trials"].sum() == len(human_trials_df)
    assert (
        frame["valid_rt_count"].sum()
        == len(valid_rt_df)
    )


# 10. Genel araştırma özeti

overall = rt_overall_df.iloc[0]

fastest = rt_category_df.iloc[0]
slowest = rt_category_df.iloc[-1]

print("\nVISUALLIMIT — Tepki Süresi Analiz Özeti")
print("=" * 60)

print("Toplam deney:", len(rt_analysis_df))
print("Geçerli RT:", len(valid_rt_df))
print("Eksik RT:", rt_analysis_df["rt_missing"].sum())
print("Geçersiz RT:", rt_analysis_df["rt_invalid"].sum())
print("Aykırı RT:", rt_analysis_df["rt_outlier"].sum())

print("\nOrtalama RT:", round(overall["mean_rt"], 4))
print("Medyan RT:", round(overall["median_rt"], 4))
print("Standart sapma:", round(overall["std_rt"], 4))
print("Çarpıklık:", round(overall["skewness"], 4))

print("\nEn düşük medyan RT:")
print(
    fastest["category"],
    round(fastest["median_rt"], 4)
)

print("\nEn yüksek medyan RT:")
print(
    slowest["category"],
    round(slowest["median_rt"], 4)
)

print("\nRT birimi:", RT_UNIT)
print("Kaydedilen analiz tablosu: 11")
print("Oluşturulan grafik: 9")
print("Kaydedilen grafik dosyası: 18 (PNG + SVG)")

print("\nBAŞARILI: İnsan tepki süresi analizi tamamlandı.")
