# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 99
# VISUALLIMIT — Participant-Level Perceptual Analysis

# 1. Katılımcı ve oturum yapısı

participant_df = sat_df.copy()

PARTICIPANT_KEYS = ["dataset", "subj"]
SESSION_KEYS = PARTICIPANT_KEYS + ["Session"]

participant_df["participant_id"] = (
    participant_df["dataset"].astype(str)
    + " | "
    + participant_df["subj"].astype(str)
)

participant_df["response_label"] = (
    participant_df["object_response"]
    .astype("string")
    .str.strip()
    .str.lower()
    .fillna("__no_response__")
)

participant_df.loc[
    participant_df["no_response"],
    "response_label"
] = "__no_response__"

participant_structure_df = (
    participant_df
    .groupby("dataset", observed=True)
    .agg(
        participant_count=("subj", "nunique"),
        session_labels=("Session", "nunique"),
        total_trials=("is_correct", "size"),
        unique_images=("source_id", "nunique")
    )
    .reindex(DATASET_ORDER)
    .reset_index()
)

print("1. KATILIMCI YAPISI")
display(participant_structure_df)

save_table(
    participant_structure_df,
    "48_participant_structure"
)


# 2. Tekrar kullanılabilir performans fonksiyonu

def calculate_participant_performance(frame, keys):

    result = (
        frame.groupby(keys, observed=True)
        .agg(
            total_trials=("is_correct", "size"),
            correct_trials=("is_correct", "sum"),
            accuracy=("is_correct", "mean"),
            valid_rt_count=("rt_clean", "count"),
            mean_rt=("rt_clean", "mean"),
            median_rt=("rt_clean", "median"),
            std_rt=("rt_clean", "std"),
            missing_rt=("rt_missing", "sum"),
            no_response_count=("no_response", "sum")
        )
        .reset_index()
    )

    result["accuracy_pct"] = result["accuracy"] * 100

    result["error_rate_pct"] = (
        100 - result["accuracy_pct"]
    )

    result["above_chance_pp"] = (
        result["accuracy_pct"] - CHANCE_LEVEL
    )

    result["no_response_pct"] = (
        result["no_response_count"]
        / result["total_trials"] * 100
    )

    return result

# %% Original notebook cell 100
# 3. Katılımcı, koşul, kategori ve oturum performansı

participant_performance_df = (
    calculate_participant_performance(
        participant_df, PARTICIPANT_KEYS
    )
)

participant_condition_df = (
    calculate_participant_performance(
        participant_df,
        PARTICIPANT_KEYS + ["condition_normalized"]
    )
    .merge(
        condition_mapping_df,
        on=["dataset", "condition_normalized"],
        validate="many_to_one"
    )
    .sort_values(
        PARTICIPANT_KEYS + ["condition_rank"]
    )
)

participant_category_df = (
    calculate_participant_performance(
        participant_df,
        PARTICIPANT_KEYS + ["category"]
    )
)

participant_session_df = (
    calculate_participant_performance(
        participant_df, SESSION_KEYS
    )
)

participant_condition_category_df = (
    calculate_participant_performance(
        participant_df,
        PARTICIPANT_KEYS
        + ["condition_normalized", "category"]
    )
)

participant_tables = {
    "49_participant_performance":
        participant_performance_df,
    "50_participant_condition_performance":
        participant_condition_df,
    "51_participant_category_performance":
        participant_category_df,
    "52_participant_session_performance":
        participant_session_df,
    "53_participant_condition_category":
        participant_condition_category_df
}

for filename, frame in participant_tables.items():
    save_table(frame, filename)

print("\n2. BİREYSEL PERFORMANS")
display(participant_performance_df.round(4))


# 4. Katılımcı bazlı referans performansı

participant_reference_df = (
    participant_condition_df
    .loc[participant_condition_df["is_reference"]]
    [PARTICIPANT_KEYS + ["accuracy_pct"]]
    .rename(columns={
        "accuracy_pct": "reference_accuracy_pct"
    })
)

participant_condition_df = (
    participant_condition_df.merge(
        participant_reference_df,
        on=PARTICIPANT_KEYS,
        validate="many_to_one"
    )
)

participant_condition_df["accuracy_loss_pp"] = (
    participant_condition_df["reference_accuracy_pct"]
    - participant_condition_df["accuracy_pct"]
)

participant_condition_df["retention_pct"] = (
    participant_condition_df["accuracy_pct"]
    / participant_condition_df[
        "reference_accuracy_pct"
    ].replace(0, np.nan) * 100
)

participant_condition_df["adjusted_retention_pct"] = (
    participant_condition_df["accuracy_pct"]
    - CHANCE_LEVEL
) / (
    participant_condition_df["reference_accuracy_pct"]
    - CHANCE_LEVEL
).where(
    participant_condition_df["reference_accuracy_pct"]
    > CHANCE_LEVEL
) * 100

save_table(
    participant_condition_df,
    "50_participant_condition_performance"
)

# %% Original notebook cell 101
# 5. Bireysel algısal dayanıklılık ve AUC

participant_robustness_records = []

for (dataset, subject), subset in (
    participant_condition_df.groupby(
        PARTICIPANT_KEYS, observed=True
    )
):

    subset = subset.sort_values("condition_rank")

    reference = subset.iloc[0]
    final = subset.iloc[-1]

    is_binary = bool(reference["is_binary"])

    x = subset["normalized_condition_rank"].to_numpy()
    y = subset["accuracy_pct"].to_numpy()

    adjusted_y = subset[
        "adjusted_retention_pct"
    ].to_numpy()

    complete_curve = (
        len(subset) == len(CONDITION_ORDER[dataset])
        and subset["condition_normalized"].nunique()
        == len(CONDITION_ORDER[dataset])
    )

    accuracy_auc = (
        np.trapezoid(y, x)
        if complete_curve and not is_binary
        else np.nan
    )

    retention_auc = (
        np.trapezoid(adjusted_y, x)
        if complete_curve
        and not is_binary
        and np.isfinite(adjusted_y).all()
        else np.nan
    )

    participant_robustness_records.append({
        "dataset": dataset,
        "subj": subject,
        "condition_count": len(subset),
        "complete_curve": complete_curve,
        "reference_accuracy_pct": reference["accuracy_pct"],
        "final_accuracy_pct": final["accuracy_pct"],
        "accuracy_loss_pp": final["accuracy_loss_pp"],
        "retention_pct": final["retention_pct"],
        "accuracy_auc_pct": accuracy_auc,
        "retention_auc_pct": retention_auc,
        "is_binary": is_binary
    })

participant_robustness_df = pd.DataFrame(
    participant_robustness_records
)

save_table(
    participant_robustness_df,
    "54_participant_robustness"
)

print("\n3. BİREYSEL ALGISAL DAYANIKLILIK")
display(participant_robustness_df.round(4))

# %% Original notebook cell 102
# 6. Katılımcılar arası değişkenlik

participant_variability_df = (
    participant_performance_df
    .groupby("dataset", observed=True)
    .agg(
        participant_count=("subj", "nunique"),
        mean_accuracy_pct=("accuracy_pct", "mean"),
        std_accuracy_pct=("accuracy_pct", "std"),
        min_accuracy_pct=("accuracy_pct", "min"),
        max_accuracy_pct=("accuracy_pct", "max"),
        mean_median_rt=("median_rt", "mean"),
        std_median_rt=("median_rt", "std"),
        min_median_rt=("median_rt", "min"),
        max_median_rt=("median_rt", "max")
    )
    .reset_index()
)

participant_variability_df["accuracy_range_pp"] = (
    participant_variability_df["max_accuracy_pct"]
    - participant_variability_df["min_accuracy_pct"]
)

participant_variability_df["rt_range"] = (
    participant_variability_df["max_median_rt"]
    - participant_variability_df["min_median_rt"]
)

participant_condition_variability_df = (
    participant_condition_df
    .groupby(
        ["dataset", "condition_normalized"],
        observed=True
    )
    .agg(
        participant_count=("subj", "nunique"),
        mean_accuracy_pct=("accuracy_pct", "mean"),
        std_accuracy_pct=("accuracy_pct", "std"),
        min_accuracy_pct=("accuracy_pct", "min"),
        max_accuracy_pct=("accuracy_pct", "max")
    )
    .reset_index()
    .merge(
        condition_mapping_df,
        on=["dataset", "condition_normalized"],
        validate="one_to_one"
    )
)

participant_condition_variability_df[
    "accuracy_range_pp"
] = (
    participant_condition_variability_df["max_accuracy_pct"]
    - participant_condition_variability_df["min_accuracy_pct"]
)

save_table(
    participant_variability_df,
    "55_participant_variability"
)

save_table(
    participant_condition_variability_df,
    "56_participant_condition_variability"
)

print("\n4. KATILIMCILAR ARASI DEĞİŞKENLİK")
display(participant_variability_df.round(4))

# %% Original notebook cell 103
# 7. Aynı görüntülere verilen yanıtların eşleştirilmesi

AGREEMENT_KEYS = [
    "dataset",
    "source_id",
    "condition_normalized",
    "category"
]

agreement_structure_df = (
    participant_df
    .groupby(AGREEMENT_KEYS, observed=True)
    .agg(
        rating_count=("response_label", "size"),
        unique_raters=("subj", "nunique"),
        unique_responses=("response_label", "nunique"),
        correct_responses=("is_correct", "sum"),
        no_response_count=("no_response", "sum")
    )
    .reset_index()
)

agreement_structure_df["complete_panel"] = (
    (agreement_structure_df["rating_count"] == 4)
    & (agreement_structure_df["unique_raters"] == 4)
)

agreement_structure_df["unanimous_response"] = (
    agreement_structure_df["unique_responses"] == 1
)

agreement_structure_df["unanimous_correct"] = (
    agreement_structure_df["correct_responses"] == 4
)

agreement_structure_df["unanimous_incorrect"] = (
    agreement_structure_df["correct_responses"] == 0
)

complete_keys_df = agreement_structure_df.loc[
    agreement_structure_df["complete_panel"],
    AGREEMENT_KEYS
]

agreement_trials_df = participant_df.merge(
    complete_keys_df,
    on=AGREEMENT_KEYS,
    validate="many_to_one"
)

save_table(
    agreement_structure_df,
    "57_image_agreement_structure"
)

print("\n5. GÖRÜNTÜ BAZLI KATILIMCI EŞLEŞMESİ")

print("Toplam görüntü:", len(agreement_structure_df))

print(
    "Dört farklı katılımcılı görüntü:",
    agreement_structure_df["complete_panel"].sum()
)

print(
    "Eksik veya tekrarlı katılımcı paneli:",
    (~agreement_structure_df["complete_panel"]).sum()
)

# %% Original notebook cell 104
# 8. Fleiss' Kappa ve gözlemlenen uyum

def calculate_fleiss_agreement(frame, response_column):

    if frame.empty:
        return {
            "image_count": 0,
            "rating_count": 0,
            "observed_agreement_pct": np.nan,
            "expected_agreement_pct": np.nan,
            "fleiss_kappa": np.nan,
            "unanimous_agreement_pct": np.nan
        }

    counts = (
        frame.groupby(
            AGREEMENT_KEYS + [response_column],
            observed=True
        )
        .size()
        .unstack(fill_value=0)
    )

    matrix = counts.to_numpy(dtype=float)
    ratings_per_image = matrix.sum(axis=1)

    if (
        len(matrix) == 0
        or not np.all(ratings_per_image == 4)
    ):
        raise ValueError(
            "Fleiss Kappa requires four ratings per image."
        )

    n = 4

    item_agreement = (
        (matrix ** 2).sum(axis=1) - n
    ) / (n * (n - 1))

    observed = item_agreement.mean()

    category_proportions = (
        matrix.sum(axis=0) / matrix.sum()
    )

    expected = np.sum(category_proportions ** 2)

    kappa = (
        (observed - expected) / (1 - expected)
        if not np.isclose(expected, 1)
        else np.nan
    )

    return {
        "image_count": len(matrix),
        "rating_count": int(matrix.sum()),
        "observed_agreement_pct": observed * 100,
        "expected_agreement_pct": expected * 100,
        "fleiss_kappa": kappa,
        "unanimous_agreement_pct": (
            (matrix.max(axis=1) == n).mean() * 100
        )
    }


# Kategori yanıtı ve doğruluk uyumu ayrı hesaplanır.

agreement_records = []

agreement_groups = [
    ("Overall", agreement_trials_df)
] + list(
    agreement_trials_df.groupby(
        "dataset", observed=True
    )
)

for dataset, subset in agreement_groups:

    for response_type, column in [
        ("Object Response", "response_label"),
        ("Correctness", "is_correct")
    ]:

        agreement_records.append({
            "dataset": dataset,
            "agreement_type": response_type,
            **calculate_fleiss_agreement(
                subset, column
            )
        })

participant_agreement_df = pd.DataFrame(
    agreement_records
)

save_table(
    participant_agreement_df,
    "58_participant_fleiss_agreement"
)

print("\n6. KATILIMCILAR ARASI UYUM")
display(participant_agreement_df.round(4))

# %% Original notebook cell 105
# 9. Koşul bazlı Fleiss' Kappa

condition_agreement_records = []

for (dataset, condition), subset in (
    agreement_trials_df.groupby(
        ["dataset", "condition_normalized"],
        observed=True
    )
):

    condition_agreement_records.append({
        "dataset": dataset,
        "condition_normalized": condition,
        **calculate_fleiss_agreement(
            subset, "response_label"
        )
    })

participant_condition_agreement_df = (
    pd.DataFrame(condition_agreement_records)
    .merge(
        condition_mapping_df,
        on=["dataset", "condition_normalized"],
        validate="one_to_one"
    )
    .sort_values(["dataset", "condition_rank"])
)

save_table(
    participant_condition_agreement_df,
    "59_condition_fleiss_agreement"
)


# 10. Yanıtsız deneylere karşı uyum duyarlılığı

answered_keys_df = agreement_structure_df.loc[
    agreement_structure_df["complete_panel"]
    & (agreement_structure_df["no_response_count"] == 0),
    AGREEMENT_KEYS
]

answered_agreement_trials_df = (
    agreement_trials_df.merge(
        answered_keys_df,
        on=AGREEMENT_KEYS,
        validate="many_to_one"
    )
)

agreement_sensitivity_records = []

for dataset in ["Overall"] + DATASET_ORDER:

    for variant, frame in [
        ("All Complete Panels", agreement_trials_df),
        ("All Four Answered", answered_agreement_trials_df)
    ]:

        subset = (
            frame
            if dataset == "Overall"
            else frame.loc[frame["dataset"] == dataset]
        )

        agreement_sensitivity_records.append({
            "dataset": dataset,
            "variant": variant,
            **calculate_fleiss_agreement(
                subset, "response_label"
            )
        })

agreement_sensitivity_df = pd.DataFrame(
    agreement_sensitivity_records
)

save_table(
    agreement_sensitivity_df,
    "60_agreement_sensitivity"
)

# %% Original notebook cell 106
# 11. İkili katılımcı uyumu

from itertools import combinations

pairwise_records = []

for dataset, subset in agreement_trials_df.groupby(
    "dataset", observed=True
):

    response_matrix = subset.pivot(
        index=AGREEMENT_KEYS,
        columns="subj",
        values="response_label"
    )

    for subject_a, subject_b in combinations(
        response_matrix.columns, 2
    ):

        paired = response_matrix[
            [subject_a, subject_b]
        ].dropna()

        a = paired[subject_a]
        b = paired[subject_b]

        observed = (a == b).mean()

        categories = sorted(
            set(a.unique()) | set(b.unique())
        )

        pa = a.value_counts(normalize=True).reindex(
            categories, fill_value=0
        )

        pb = b.value_counts(normalize=True).reindex(
            categories, fill_value=0
        )

        expected = (pa * pb).sum()

        kappa = (
            (observed - expected) / (1 - expected)
            if not np.isclose(expected, 1)
            else np.nan
        )

        pairwise_records.append({
            "dataset": dataset,
            "subject_a": subject_a,
            "subject_b": subject_b,
            "image_count": len(paired),
            "agreement_pct": observed * 100,
            "cohen_kappa": kappa
        })

participant_pairwise_df = pd.DataFrame(
    pairwise_records
)

save_table(
    participant_pairwise_df,
    "61_participant_pairwise_agreement"
)


# 12. Oturum içi deney sırası analizi

participant_df["trial_numeric"] = pd.to_numeric(
    participant_df["trial"], errors="coerce"
)

trial_order_df = participant_df.loc[
    participant_df["trial_numeric"].notna()
    & participant_df["Session"].notna()
    & participant_df["subj"].notna()
].copy()

session_groups = trial_order_df.groupby(
    SESSION_KEYS, observed=True
)

trial_min = session_groups[
    "trial_numeric"
].transform("min")

trial_max = session_groups[
    "trial_numeric"
].transform("max")

trial_order_df["normalized_trial_order"] = (
    trial_order_df["trial_numeric"] - trial_min
) / (
    trial_max - trial_min
).replace(0, np.nan)

trial_order_df["trial_block"] = pd.cut(
    trial_order_df["normalized_trial_order"],
    bins=np.linspace(0, 1, 6),
    labels=[1, 2, 3, 4, 5],
    include_lowest=True
)

trial_block_df = calculate_participant_performance(
    trial_order_df,
    PARTICIPANT_KEYS + ["trial_block"]
)

dataset_trial_block_df = (
    calculate_participant_performance(
        trial_order_df,
        ["dataset", "trial_block"]
    )
)

# Koşul dağılımının deney sırasına göre değişimi

trial_block_condition_df = (
    trial_order_df.groupby(
        ["dataset", "trial_block", "condition_normalized"],
        observed=True
    )
    .size()
    .reset_index(name="trial_count")
)

trial_block_condition_df["condition_share_pct"] = (
    trial_block_condition_df["trial_count"]
    / trial_block_condition_df.groupby(
        ["dataset", "trial_block"],
        observed=True
    )["trial_count"].transform("sum") * 100
)

save_table(
    trial_block_df,
    "62_participant_trial_blocks"
)

save_table(
    dataset_trial_block_df,
    "63_dataset_trial_blocks"
)

save_table(
    trial_block_condition_df,
    "64_trial_block_condition_distribution"
)

print("\n7. OTURUM İÇİ DENEY SIRASI")
display(dataset_trial_block_df.round(4))

# %% Original notebook cell 107
# 13. Katılımcı ve oturum içi koşul merkezleme

order_effect_records = []

for dataset, subset in trial_order_df.groupby(
    "dataset", observed=True
):

    subset = subset.copy()

    groups = subset.groupby(
        SESSION_KEYS + ["condition_normalized"],
        observed=True
    )

    subset["order_centered"] = (
        subset["normalized_trial_order"]
        - groups["normalized_trial_order"].transform("mean")
    )

    subset["accuracy_centered"] = (
        subset["correct_numeric"]
        - groups["correct_numeric"].transform("mean")
    )

    valid_subset = subset.loc[
        subset["rt_valid"]
    ].copy()

    rt_groups = valid_subset.groupby(
        SESSION_KEYS + ["condition_normalized"],
        observed=True
    )

    valid_subset["rt_centered"] = (
        valid_subset["rt_clean"]
        - rt_groups["rt_clean"].transform("mean")
    )

    valid_subset["order_rt_centered"] = (
        valid_subset["normalized_trial_order"]
        - rt_groups["normalized_trial_order"].transform("mean")
    )

    for metric, x, y in [
        (
            "Accuracy",
            subset["order_centered"],
            subset["accuracy_centered"]
        ),
        (
            "Reaction Time",
            valid_subset["order_rt_centered"],
            valid_subset["rt_centered"]
        )
    ]:

        order_effect_records.append({
            "dataset": dataset,
            "metric": metric,
            **calculate_sat_correlation(x, y)
        })

participant_order_effect_df = pd.DataFrame(
    order_effect_records
)

save_table(
    participant_order_effect_df,
    "65_participant_order_effects"
)

# %% Original notebook cell 108
# 14. Grafikler

# Grafik 43 — Katılımcı bazlı doğruluk

plot_df = participant_performance_df.copy()

plot_df["dataset_label"] = (
    plot_df["dataset"].map(DATASET_LABELS)
)

plot_df["subject_label"] = (
    plot_df["subj"].astype(str)
)

fig, ax = plt.subplots(figsize=(14, 7))

sns.barplot(
    data=plot_df,
    x="dataset_label",
    y="accuracy_pct",
    hue="subject_label",
    order=[DATASET_LABELS[d] for d in DATASET_ORDER],
    errorbar=None,
    palette="Set2",
    ax=ax
)

ax.axhline(
    CHANCE_LEVEL,
    color="#DC2626",
    linestyle="--",
    label="Chance Level"
)

ax.set_ylim(0, 105)
ax.set_xlabel("Distortion Type")
ax.set_ylabel("Human Accuracy (%)")
ax.set_title("Individual Recognition Performance")
ax.tick_params(axis="x", rotation=20)
ax.legend(title="Participant Label")

save_figure(fig, "43_participant_accuracy")


# Grafik 44 — Bireysel tepki süreleri

fig, ax = plt.subplots(figsize=(14, 7))

sns.barplot(
    data=plot_df,
    x="dataset_label",
    y="median_rt",
    hue="subject_label",
    order=[DATASET_LABELS[d] for d in DATASET_ORDER],
    errorbar=None,
    palette="Set2",
    ax=ax
)

ax.set_xlabel("Distortion Type")
ax.set_ylabel("Median Reaction Time (s)")
ax.set_title("Individual Reaction Time Differences")
ax.tick_params(axis="x", rotation=20)
ax.legend(title="Participant Label")

save_figure(fig, "44_participant_reaction_time")


# Grafik 45 — Bireysel algısal dayanıklılık eğrileri

fig, axes = plt.subplots(
    2, 3, figsize=(20, 11),
    sharey=True
)

for ax, dataset in zip(axes.flat, DATASET_ORDER):

    subset = participant_condition_df.loc[
        participant_condition_df["dataset"] == dataset
    ]

    for subject, group in subset.groupby(
        "subj", observed=True
    ):

        group = group.sort_values("condition_rank")

        ax.plot(
            group["condition_rank"],
            group["accuracy_pct"],
            marker="o",
            linewidth=1.8,
            alpha=.85,
            label=str(subject)
        )

    ax.axhline(
        CHANCE_LEVEL,
        color="#DC2626",
        linestyle="--"
    )

    ax.set_xticks(
        range(len(CONDITION_ORDER[dataset]))
    )

    ax.set_xticklabels(
        CONDITION_ORDER[dataset]
    )

    ax.set_title(DATASET_LABELS[dataset])
    ax.set_xlabel(CONDITION_PARAMETERS[dataset])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend(title="Participant", fontsize=8)

fig.suptitle(
    "Individual Perceptual Robustness Curves",
    fontsize=19,
    fontweight="bold"
)

save_figure(fig, "45_participant_condition_curves")


# Grafik 46 — Bireysel AUC karşılaştırması

plot_auc = participant_robustness_df.loc[
    ~participant_robustness_df["is_binary"]
].copy()

plot_auc["dataset_label"] = (
    plot_auc["dataset"].map(DATASET_LABELS)
)

plot_auc["subject_label"] = (
    plot_auc["subj"].astype(str)
)

fig, ax = plt.subplots(figsize=(13, 7))

sns.barplot(
    data=plot_auc,
    x="dataset_label",
    y="accuracy_auc_pct",
    hue="subject_label",
    order=[
        DATASET_LABELS[d] for d in DATASET_ORDER
        if d != "power-equalisation"
    ],
    palette="Set2",
    errorbar=None,
    ax=ax
)

ax.set_ylim(0, 105)
ax.set_xlabel("Distortion Type")
ax.set_ylabel("Normalized-Rank Accuracy AUC (%)")
ax.set_title("Individual Perceptual Robustness AUC")
ax.legend(title="Participant Label")

save_figure(fig, "46_participant_auc")


# Grafik 47 — Katılımcı × kategori matrisi

plot_category = participant_category_df.copy()

plot_category["participant_id"] = (
    plot_category["dataset"].astype(str)
    + " | "
    + plot_category["subj"].astype(str)
)

category_matrix = plot_category.pivot(
    index="participant_id",
    columns="category",
    values="accuracy_pct"
).reindex(columns=CATEGORY_ORDER)

fig, ax = plt.subplots(figsize=(18, 13))

sns.heatmap(
    category_matrix,
    annot=True,
    fmt=".0f",
    cmap="YlGnBu",
    vmin=0,
    vmax=100,
    linewidths=.4,
    annot_kws={"fontsize": 8},
    cbar_kws={"label": "Accuracy (%)"},
    ax=ax
)

ax.set_xlabel("Object Category")
ax.set_ylabel("Dataset | Participant")
ax.set_title("Individual Category Recognition Profiles")

save_figure(fig, "47_participant_category_heatmap")


# Grafik 48 — Koşullara göre bireysel değişkenlik

fig, axes = plt.subplots(
    2, 3, figsize=(19, 10),
    sharey=True
)

for ax, dataset in zip(axes.flat, DATASET_ORDER):

    subset = participant_condition_variability_df.loc[
        participant_condition_variability_df["dataset"]
        == dataset
    ].sort_values("condition_rank")

    x = subset["condition_rank"].to_numpy()

    ax.plot(
        x,
        subset["mean_accuracy_pct"],
        marker="o",
        color=DATASET_COLORS[dataset],
        linewidth=2
    )

    ax.fill_between(
        x,
        subset["min_accuracy_pct"].to_numpy(),
        subset["max_accuracy_pct"].to_numpy(),
        color=DATASET_COLORS[dataset],
        alpha=.2,
        label="Participant Min–Max"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(subset["condition_normalized"])
    ax.set_title(DATASET_LABELS[dataset])
    ax.set_xlabel(CONDITION_PARAMETERS[dataset])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)

fig.suptitle(
    "Inter-Participant Variability Across Conditions",
    fontsize=19,
    fontweight="bold"
)

save_figure(fig, "48_participant_variability")


# Grafik 49 — Fleiss Kappa karşılaştırması

plot_agreement = participant_agreement_df.copy()

plot_agreement["dataset_label"] = (
    plot_agreement["dataset"]
    .map(DATASET_LABELS)
    .fillna("Overall")
)

fig, ax = plt.subplots(figsize=(14, 7))

sns.barplot(
    data=plot_agreement,
    x="dataset_label",
    y="fleiss_kappa",
    hue="agreement_type",
    order=["Overall"] + [
        DATASET_LABELS[d] for d in DATASET_ORDER
    ],
    palette=[HUMAN_COLOR, "#0D9488"],
    errorbar=None,
    ax=ax
)

ax.axhline(0, color="#334155", linewidth=1)
ax.set_ylim(-.4, 1.05)
ax.set_xlabel("Distortion Type")
ax.set_ylabel("Fleiss' Kappa")
ax.set_title("Chance-Adjusted Inter-Participant Agreement")
ax.tick_params(axis="x", rotation=20)
ax.legend(title="Agreement Type")

save_figure(fig, "49_fleiss_agreement")


# Grafik 50 — Koşul bazlı katılımcı uyumu

fig, axes = plt.subplots(
    2, 3, figsize=(19, 10),
    sharey=True
)

for ax, dataset in zip(axes.flat, DATASET_ORDER):

    subset = participant_condition_agreement_df.loc[
        participant_condition_agreement_df["dataset"]
        == dataset
    ].sort_values("condition_rank")

    ax.plot(
        subset["condition_rank"],
        subset["fleiss_kappa"],
        marker="o",
        linewidth=2.2,
        color=DATASET_COLORS[dataset]
    )

    ax.axhline(
        0, color="#334155", linestyle="--"
    )

    ax.set_xticks(subset["condition_rank"])
    ax.set_xticklabels(subset["condition_normalized"])
    ax.set_title(DATASET_LABELS[dataset])
    ax.set_xlabel(CONDITION_PARAMETERS[dataset])
    ax.set_ylabel("Fleiss' Kappa")
    ax.set_ylim(-.4, 1.05)

fig.suptitle(
    "Human Agreement Across Visual Distortion Conditions",
    fontsize=19,
    fontweight="bold"
)

save_figure(fig, "50_condition_agreement")


# Grafik 51 — İkili katılımcı uyum matrisleri

fig, axes = plt.subplots(
    2, 3, figsize=(17, 11)
)

for ax, dataset in zip(axes.flat, DATASET_ORDER):

    subset = participant_pairwise_df.loc[
        participant_pairwise_df["dataset"] == dataset
    ]

    subjects = sorted(
        set(subset["subject_a"])
        | set(subset["subject_b"])
    )

    matrix = pd.DataFrame(
        np.nan,
        index=subjects,
        columns=subjects
    )

    for _, row in subset.iterrows():

        a = row["subject_a"]
        b = row["subject_b"]

        matrix.loc[a, b] = row["cohen_kappa"]
        matrix.loc[b, a] = row["cohen_kappa"]

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        cbar=False,
        linewidths=.5,
        ax=ax
    )

    ax.set_title(DATASET_LABELS[dataset])
    ax.set_xlabel("Participant")
    ax.set_ylabel("Participant")

fig.suptitle(
    "Pairwise Human Agreement — Cohen's Kappa",
    fontsize=19,
    fontweight="bold"
)

save_figure(fig, "51_pairwise_agreement")


# Grafik 52 — Oturum sırasına göre doğruluk

fig, ax = plt.subplots(figsize=(12, 7))

for dataset in DATASET_ORDER:

    subset = dataset_trial_block_df.loc[
        dataset_trial_block_df["dataset"] == dataset
    ].sort_values("trial_block")

    ax.plot(
        subset["trial_block"].astype(int),
        subset["accuracy_pct"],
        marker="o",
        linewidth=2,
        color=DATASET_COLORS[dataset],
        label=DATASET_LABELS[dataset]
    )

ax.set_xticks(range(1, 6))
ax.set_xlabel("Normalized Session Block")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 105)
ax.set_title("Recognition Performance Across Session Progress")
ax.legend()

save_figure(fig, "52_session_accuracy")


# Grafik 53 — Oturum sırasına göre tepki süresi

fig, ax = plt.subplots(figsize=(12, 7))

for dataset in DATASET_ORDER:

    subset = dataset_trial_block_df.loc[
        dataset_trial_block_df["dataset"] == dataset
    ].sort_values("trial_block")

    ax.plot(
        subset["trial_block"].astype(int),
        subset["median_rt"],
        marker="o",
        linewidth=2,
        color=DATASET_COLORS[dataset],
        label=DATASET_LABELS[dataset]
    )

ax.set_xticks(range(1, 6))
ax.set_xlabel("Normalized Session Block")
ax.set_ylabel("Median Reaction Time (s)")
ax.set_title("Reaction Time Across Session Progress")
ax.legend()

save_figure(fig, "53_session_reaction_time")


# Grafik 54 — Koşul merkezlemeli deney sırası ilişkisi

fig, ax = plt.subplots(figsize=(13, 7))

plot_order = participant_order_effect_df.copy()

plot_order["dataset_label"] = (
    plot_order["dataset"].map(DATASET_LABELS)
)

sns.barplot(
    data=plot_order,
    x="dataset_label",
    y="pearson_r",
    hue="metric",
    order=[DATASET_LABELS[d] for d in DATASET_ORDER],
    palette=[HUMAN_COLOR, "#EA580C"],
    errorbar=None,
    ax=ax
)

ax.axhline(0, color="#334155", linewidth=1)
ax.set_ylim(-1.05, 1.05)
ax.set_xlabel("Distortion Type")
ax.set_ylabel("Centered Pearson Correlation")
ax.set_title("Within-Session and Condition Trial Order Effects")
ax.tick_params(axis="x", rotation=20)
ax.legend(title="Performance Metric")

save_figure(fig, "54_session_order_effects")


# Grafik 55 — Power Equalisation bireysel karşılaştırması

power_participants = participant_robustness_df.loc[
    participant_robustness_df["is_binary"]
].copy()

fig, ax = plt.subplots(figsize=(10, 6))

for _, row in power_participants.iterrows():

    ax.plot(
        [0, 1],
        [
            row["reference_accuracy_pct"],
            row["final_accuracy_pct"]
        ],
        marker="o",
        linewidth=2.5,
        label=str(row["subj"])
    )

ax.set_xticks([0, 1])
ax.set_xticklabels(["Reference", "Power Equalised"])
ax.set_ylim(0, 105)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Individual Effects of Power Equalisation")
ax.legend(title="Participant")

save_figure(fig, "55_participant_power_equalisation")


# Grafik 56 — Yanıtsız deneylere karşı uyum duyarlılığı

plot_sensitivity = agreement_sensitivity_df.copy()

plot_sensitivity["dataset_label"] = (
    plot_sensitivity["dataset"]
    .map(DATASET_LABELS)
    .fillna("Overall")
)

fig, ax = plt.subplots(figsize=(14, 7))

sns.barplot(
    data=plot_sensitivity,
    x="dataset_label",
    y="fleiss_kappa",
    hue="variant",
    order=["Overall"] + [
        DATASET_LABELS[d] for d in DATASET_ORDER
    ],
    palette=[HUMAN_COLOR, "#64748B"],
    errorbar=None,
    ax=ax
)

ax.axhline(0, color="#334155", linewidth=1)
ax.set_ylim(-.4, 1.05)
ax.set_xlabel("Distortion Type")
ax.set_ylabel("Fleiss' Kappa")
ax.set_title("Agreement Sensitivity to Unanswered Trials")
ax.tick_params(axis="x", rotation=20)
ax.legend()

save_figure(fig, "56_agreement_sensitivity")

# %% Original notebook cell 109
# 15. Tutarlılık kontrolleri

assert len(participant_df) == len(human_trials_df)

assert (
    participant_df["is_correct"].sum()
    == human_trials_df["is_correct"].sum()
)

assert len(participant_performance_df) == 24
assert len(participant_category_df) == 384
assert len(participant_robustness_df) == 24

assert len(agreement_structure_df) == len(image_metadata_df)

assert (
    agreement_structure_df["rating_count"].sum()
    == len(participant_df)
)

assert (
    len(agreement_trials_df)
    == agreement_structure_df["complete_panel"].sum() * 4
)

assert (
    participant_robustness_df.loc[
        participant_robustness_df["is_binary"],
        "accuracy_auc_pct"
    ].isna().all()
)

for frame in participant_tables.values():

    assert (
        frame["total_trials"].sum()
        == len(participant_df)
    )

    assert frame["accuracy_pct"].between(
        0, 100
    ).all()

for frame in [
    participant_agreement_df,
    participant_condition_agreement_df,
    agreement_sensitivity_df
]:

    assert frame["fleiss_kappa"].dropna().between(
        -1.000001, 1.000001
    ).all()

assert participant_pairwise_df[
    "cohen_kappa"
].dropna().between(
    -1.000001, 1.000001
).all()


# 16. Genel araştırma özeti

overall_agreement = participant_agreement_df.loc[
    (participant_agreement_df["dataset"] == "Overall")
    & (
        participant_agreement_df["agreement_type"]
        == "Object Response"
    )
].iloc[0]

print("\nVISUALLIMIT — Katılımcı Analiz Özeti")
print("=" * 60)

print("Toplam deney:", len(participant_df))

print(
    "Katılımcı-veri seti kombinasyonu:",
    len(participant_performance_df)
)

print(
    "Benzersiz katılımcı etiketi:",
    participant_df["subj"].nunique()
)

print(
    "Katılımcı-oturum kombinasyonu:",
    len(participant_session_df)
)

print(
    "Katılımcı-kategori kombinasyonu:",
    len(participant_category_df)
)

print(
    "Katılımcı-koşul kombinasyonu:",
    len(participant_condition_df)
)

print(
    "Katılımcı-koşul-kategori kombinasyonu:",
    len(participant_condition_category_df)
)

print(
    "Bireysel AUC hesabı:",
    participant_robustness_df[
        "accuracy_auc_pct"
    ].notna().sum()
)

print(
    "\nTam katılımcı paneli:",
    agreement_structure_df["complete_panel"].sum()
)

print(
    "Genel gözlemlenen uyum (%):",
    round(overall_agreement["observed_agreement_pct"], 4)
)

print(
    "Genel Fleiss Kappa:",
    round(overall_agreement["fleiss_kappa"], 4)
)

print(
    "Oybirliğiyle aynı yanıt (%):",
    round(overall_agreement["unanimous_agreement_pct"], 4)
)

print(
    "İkili katılımcı karşılaştırması:",
    len(participant_pairwise_df)
)

print(
    "Deney sırası analizine dahil kayıt:",
    trial_order_df["trial_block"].notna().sum()
)

print("\nKaydedilen analiz tablosu: 18")
print("Oluşturulan grafik: 14")
print("Kaydedilen grafik dosyası: 28 (PNG + SVG)")

print("\nBAŞARILI: Katılımcı bazlı algısal analiz tamamlandı.")
