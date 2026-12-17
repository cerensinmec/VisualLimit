# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 126
# VISUALLIMIT — Image-Level Perceptual Difficulty Analysis

from PIL import Image
from itertools import combinations

# ============================================================
# 1. ANALYSIS SETUP
# ============================================================

image_difficulty_df = human_image_performance_df.copy()

IMAGE_KEYS = [
    "dataset", "source_id",
    "condition_normalized", "category"
]

DIFFICULTY_ORDER = [
    "Very Easy", "Easy", "Moderate", "Hard", "Very Hard"
]

DIFFICULTY_COLORS = dict(zip(
    DIFFICULTY_ORDER,
    ["#059669", "#84CC16", "#EAB308", "#F97316", "#DC2626"]
))

difficulty_tables = {}
difficulty_figures = []


def export_difficulty_figure(fig, filename):
    save_figure(fig, filename)
    difficulty_figures.append(filename)


assert len(image_difficulty_df) == 7360

assert not image_difficulty_df.duplicated(
    IMAGE_KEYS
).any()

assert image_difficulty_df["human_trials"].eq(4).all()

assert (
    image_difficulty_df["human_trials"].sum()
    == len(human_trials_df)
)

assert (
    image_difficulty_df["correct_responses"].sum()
    == human_trials_df["is_correct"].sum()
)

image_difficulty_df = image_difficulty_df.merge(
    condition_mapping_df,
    on=["dataset", "condition_normalized"],
    validate="many_to_one"
)

print("1. ANALİZ ORTAMI")
print("Toplam görüntü:", len(image_difficulty_df))
print("Toplam insan deneyi:",
      image_difficulty_df["human_trials"].sum())


# ============================================================
# 2. IMAGE DIFFICULTY SCORE
# ============================================================

image_difficulty_df["difficulty_score"] = (
    1 - image_difficulty_df["human_accuracy"]
)

image_difficulty_df["difficulty_pct"] = (
    image_difficulty_df["difficulty_score"] * 100
)

difficulty_mapping = {
    4: "Very Easy",
    3: "Easy",
    2: "Moderate",
    1: "Hard",
    0: "Very Hard"
}

image_difficulty_df["difficulty_level"] = pd.Categorical(
    image_difficulty_df["correct_responses"].map(
        difficulty_mapping
    ),
    categories=DIFFICULTY_ORDER,
    ordered=True
)

image_difficulty_df["all_correct"] = (
    image_difficulty_df["correct_responses"].eq(4)
)

image_difficulty_df["all_failed"] = (
    image_difficulty_df["correct_responses"].eq(0)
)

image_difficulty_df["majority_correct"] = (
    image_difficulty_df["correct_responses"].ge(3)
)

image_difficulty_df["split_correctness"] = (
    image_difficulty_df["correct_responses"].eq(2)
)

print("\n2. GÖRÜNTÜ BAZLI ZORLUK PUANLARI")

display(
    image_difficulty_df[[
        "dataset", "category", "condition_normalized",
        "correct_responses", "human_accuracy",
        "difficulty_score", "difficulty_level"
    ]].head(10)
)


# ============================================================

# %% Original notebook cell 127
# 3. HUMAN RESPONSE DISTRIBUTION
# ============================================================

image_response_counts_df = (
    confusion_df.groupby(
        IMAGE_KEYS + ["predicted_label"],
        observed=True
    )
    .size()
    .unstack(fill_value=0)
    .reindex(columns=RESPONSE_LABELS, fill_value=0)
    .reset_index()
)

image_response_counts_df = image_response_counts_df.rename(
    columns={
        label: f"vote_{label}"
        for label in RESPONSE_LABELS
    }
)

vote_columns = [
    f"vote_{label}" for label in RESPONSE_LABELS
]

answered_vote_columns = [
    f"vote_{label}" for label in TRUE_LABELS
]

image_difficulty_df = image_difficulty_df.merge(
    image_response_counts_df,
    on=IMAGE_KEYS,
    validate="one_to_one"
)

vote_matrix = image_difficulty_df[
    vote_columns
].to_numpy(dtype=int)

answered_matrix = image_difficulty_df[
    answered_vote_columns
].to_numpy(dtype=int)

assert np.all(vote_matrix.sum(axis=1) == 4)

image_difficulty_df["no_response_count"] = (
    image_difficulty_df[f"vote_{NO_RESPONSE}"]
)

image_difficulty_df["answered_count"] = (
    image_difficulty_df["human_trials"]
    - image_difficulty_df["no_response_count"]
)

image_difficulty_df["answered_accuracy"] = safe_divide(
    image_difficulty_df["correct_responses"],
    image_difficulty_df["answered_count"]
)


# ============================================================
# 4. IMAGE RESPONSE ENTROPY
# ============================================================

image_difficulty_df["image_response_entropy_bits"] = [
    shannon_entropy(row)
    for row in vote_matrix
]

image_difficulty_df["image_answered_entropy_bits"] = [
    shannon_entropy(row)
    for row in answered_matrix
]

# Maximum observable entropy with four responses is 2 bits.
image_difficulty_df["normalized_image_entropy"] = (
    image_difficulty_df["image_response_entropy_bits"]
    / np.log2(4)
)

answered_entropy_max = np.log2(
    image_difficulty_df["answered_count"].clip(lower=1)
)

image_difficulty_df["normalized_answered_entropy"] = (
    safe_divide(
        image_difficulty_df["image_answered_entropy_bits"],
        answered_entropy_max
    )
)

image_difficulty_df["distinct_response_count"] = (
    (vote_matrix > 0).sum(axis=1)
)

image_difficulty_df["distinct_answer_count"] = (
    (answered_matrix > 0).sum(axis=1)
)


# ============================================================

# %% Original notebook cell 128
# 5. HUMAN CONSENSUS & PAIRWISE AGREEMENT
# ============================================================

# Number of matching unordered response pairs.
matching_pairs = (
    vote_matrix * (vote_matrix - 1) // 2
).sum(axis=1)

total_pairs = 4 * 3 // 2

image_difficulty_df["matching_response_pairs"] = (
    matching_pairs
)

image_difficulty_df["pairwise_agreement"] = (
    matching_pairs / total_pairs
)

answered_matching_pairs = (
    answered_matrix * (answered_matrix - 1) // 2
).sum(axis=1)

answered_n = image_difficulty_df[
    "answered_count"
].to_numpy()

answered_pairs = answered_n * (answered_n - 1) // 2

image_difficulty_df["answered_pairwise_agreement"] = (
    safe_divide(answered_matching_pairs, answered_pairs)
)

image_difficulty_df["consensus_score"] = (
    vote_matrix.max(axis=1) / 4
)

image_difficulty_df["unanimous_response"] = (
    vote_matrix.max(axis=1) == 4
)

image_difficulty_df["unanimous_correct"] = (
    image_difficulty_df["correct_responses"].eq(4)
)

image_difficulty_df["unanimous_wrong"] = (
    (answered_matrix.max(axis=1) == 4)
    & image_difficulty_df["correct_responses"].eq(0)
)

image_difficulty_df["unanimous_no_response"] = (
    image_difficulty_df["no_response_count"].eq(4)
)


# ============================================================
# 6. MAJORITY & PLURALITY VOTING
# ============================================================

max_votes = answered_matrix.max(axis=1)

winner_counts = (
    answered_matrix == max_votes[:, None]
).sum(axis=1)

winner_indices = answered_matrix.argmax(axis=1)

candidate_labels = np.asarray(
    TRUE_LABELS, dtype=object
)[winner_indices]

has_answer = answered_n > 0

unique_winner = has_answer & (winner_counts == 1)

strict_majority = (
    unique_winner & (max_votes > 2)
)

image_difficulty_df["winning_vote_count"] = max_votes

image_difficulty_df["plurality_label"] = np.where(
    unique_winner, candidate_labels, None
)

image_difficulty_df["majority_label"] = np.where(
    strict_majority, candidate_labels, None
)

image_difficulty_df["vote_tie"] = (
    has_answer & (winner_counts > 1)
)

image_difficulty_df["strict_majority_exists"] = (
    strict_majority
)

image_difficulty_df["plurality_correct"] = (
    unique_winner
    & (candidate_labels == image_difficulty_df["category"])
)

image_difficulty_df["majority_vote_correct"] = (
    strict_majority
    & (candidate_labels == image_difficulty_df["category"])
)

image_difficulty_df["vote_status"] = np.select(
    [
        ~has_answer,
        image_difficulty_df["vote_tie"],
        image_difficulty_df["unanimous_correct"],
        image_difficulty_df["unanimous_wrong"],
        image_difficulty_df["majority_vote_correct"],
        strict_majority
    ],
    [
        "No Response",
        "Tie",
        "Unanimous Correct",
        "Unanimous Wrong",
        "Majority Correct",
        "Majority Wrong"
    ],
    default="Plurality Without Majority"
)

vote_summary_df = (
    image_difficulty_df.groupby(
        "vote_status", observed=True
    )
    .size()
    .reset_index(name="image_count")
)

vote_summary_df["image_pct"] = (
    vote_summary_df["image_count"]
    / len(image_difficulty_df) * 100
)

difficulty_tables["91_image_vote_summary"] = vote_summary_df

print("\n3. İNSAN UYUMU VE ÇOĞUNLUK OYLAMASI")
display(vote_summary_df.round(4))


# ============================================================

# %% Original notebook cell 129
# 7. DIFFICULTY DISTRIBUTION
# ============================================================

def calculate_difficulty_distribution(frame, group_columns):

    result = (
        frame.groupby(
            group_columns + ["difficulty_level"],
            observed=True
        )
        .size()
        .reset_index(name="image_count")
    )

    result["group_total"] = result.groupby(
        group_columns, observed=True
    )["image_count"].transform("sum")

    result["image_pct"] = (
        result["image_count"]
        / result["group_total"] * 100
    )

    return result


image_difficulty_df["overall_group"] = "Overall"

overall_difficulty_distribution_df = (
    calculate_difficulty_distribution(
        image_difficulty_df, ["overall_group"]
    )
)

dataset_difficulty_distribution_df = (
    calculate_difficulty_distribution(
        image_difficulty_df, ["dataset"]
    )
)

condition_difficulty_distribution_df = (
    calculate_difficulty_distribution(
        image_difficulty_df,
        ["dataset", "condition_normalized"]
    )
)

category_difficulty_distribution_df = (
    calculate_difficulty_distribution(
        image_difficulty_df, ["category"]
    )
)

difficulty_tables.update({
    "92_overall_difficulty_distribution":
        overall_difficulty_distribution_df,
    "93_dataset_difficulty_distribution":
        dataset_difficulty_distribution_df,
    "94_condition_difficulty_distribution":
        condition_difficulty_distribution_df,
    "95_category_difficulty_distribution":
        category_difficulty_distribution_df
})

print("\n4. GENEL ZORLUK DAĞILIMI")
display(overall_difficulty_distribution_df.round(4))


# ============================================================
# 8. MULTILEVEL DIFFICULTY STATISTICS
# ============================================================

def summarize_image_difficulty(frame, group_columns):

    result = (
        frame.groupby(group_columns, observed=True)
        .agg(
            image_count=("difficulty_score", "size"),
            mean_difficulty=("difficulty_score", "mean"),
            median_difficulty=("difficulty_score", "median"),
            std_difficulty=("difficulty_score", "std"),
            mean_accuracy=("human_accuracy", "mean"),
            mean_entropy=("normalized_image_entropy", "mean"),
            mean_consensus=("consensus_score", "mean"),
            mean_agreement=("pairwise_agreement", "mean"),
            mean_answered_agreement=(
                "answered_pairwise_agreement", "mean"
            ),
            all_correct_count=("all_correct", "sum"),
            all_failed_count=("all_failed", "sum"),
            unanimous_wrong_count=("unanimous_wrong", "sum"),
            majority_correct_count=(
                "majority_vote_correct", "sum"
            ),
            majority_available_count=(
                "strict_majority_exists", "sum"
            ),
            tie_count=("vote_tie", "sum"),
            no_response_count=("no_response_count", "sum"),
            total_trials=("human_trials", "sum")
        )
        .reset_index()
    )

    for column in [
        "all_correct", "all_failed",
        "unanimous_wrong", "majority_correct",
        "majority_available", "tie"
    ]:

        result[f"{column}_pct"] = (
            result[f"{column}_count"]
            / result["image_count"] * 100
        )

    result["mean_difficulty_pct"] = (
        result["mean_difficulty"] * 100
    )

    result["mean_accuracy_pct"] = (
        result["mean_accuracy"] * 100
    )

    result["no_response_pct"] = (
        result["no_response_count"]
        / result["total_trials"] * 100
    )

    result["conditional_majority_accuracy_pct"] = (
        safe_divide(
            result["majority_correct_count"],
            result["majority_available_count"]
        ) * 100
    )

    return result


overall_image_difficulty_df = summarize_image_difficulty(
    image_difficulty_df, ["overall_group"]
)

dataset_image_difficulty_df = summarize_image_difficulty(
    image_difficulty_df, ["dataset"]
)

condition_image_difficulty_df = summarize_image_difficulty(
    image_difficulty_df,
    ["dataset", "condition_normalized"]
).merge(
    condition_mapping_df,
    on=["dataset", "condition_normalized"],
    validate="one_to_one"
).sort_values(["dataset", "condition_rank"])

category_image_difficulty_df = summarize_image_difficulty(
    image_difficulty_df, ["category"]
)

dataset_category_difficulty_df = summarize_image_difficulty(
    image_difficulty_df, ["dataset", "category"]
)

condition_category_difficulty_df = summarize_image_difficulty(
    image_difficulty_df,
    ["dataset", "condition_normalized", "category"]
).merge(
    condition_mapping_df,
    on=["dataset", "condition_normalized"],
    validate="many_to_one"
)

difficulty_tables.update({
    "96_overall_image_difficulty":
        overall_image_difficulty_df,
    "97_dataset_image_difficulty":
        dataset_image_difficulty_df,
    "98_condition_image_difficulty":
        condition_image_difficulty_df,
    "99_category_image_difficulty":
        category_image_difficulty_df,
    "100_dataset_category_difficulty":
        dataset_category_difficulty_df,
    "101_condition_category_difficulty":
        condition_category_difficulty_df
})

print("\n5. VERİ SETİ BAZLI GÖRÜNTÜ ZORLUĞU")

display(
    dataset_image_difficulty_df[[
        "dataset", "image_count", "mean_difficulty_pct",
        "all_correct_pct", "all_failed_pct",
        "mean_entropy", "mean_agreement",
        "unanimous_wrong_pct", "tie_pct"
    ]].round(4)
)


# ============================================================

# %% Original notebook cell 130
# 9. DIFFICULTY & REACTION TIME
# ============================================================

image_rt_df = (
    rt_analysis_df.groupby(
        IMAGE_KEYS, observed=True
    )
    .agg(
        image_valid_rt_count=("rt_clean", "count"),
        image_mean_rt=("rt_clean", "mean"),
        image_median_rt=("rt_clean", "median"),
        image_median_rt_no_outliers=(
            "rt_without_outliers", "median"
        )
    )
    .reset_index()
)

image_difficulty_df = image_difficulty_df.merge(
    image_rt_df,
    on=IMAGE_KEYS,
    validate="one_to_one"
)

image_difficulty_df["rt_coverage_pct"] = (
    image_difficulty_df["image_valid_rt_count"]
    / image_difficulty_df["human_trials"] * 100
)

image_rt_summary_df = (
    image_difficulty_df.groupby(
        "difficulty_level", observed=True
    )
    .agg(
        image_count=("difficulty_score", "size"),
        valid_rt_images=("image_median_rt", "count"),
        mean_image_rt=("image_mean_rt", "mean"),
        median_image_rt=("image_median_rt", "median"),
        median_rt_no_outliers=(
            "image_median_rt_no_outliers", "median"
        ),
        mean_rt_coverage=("rt_coverage_pct", "mean")
    )
    .reset_index()
)

image_rt_correlation_records = []

for group, subset in [
    ("Overall", image_difficulty_df)
] + list(
    image_difficulty_df.groupby("dataset", observed=True)
):

    for metric in [
        "image_median_rt",
        "image_median_rt_no_outliers"
    ]:

        result = calculate_sat_correlation(
            subset["difficulty_score"],
            subset[metric]
        )

        image_rt_correlation_records.append({
            "dataset": group,
            "rt_metric": metric,
            **result
        })

image_rt_correlation_df = pd.DataFrame(
    image_rt_correlation_records
)

difficulty_tables.update({
    "102_difficulty_reaction_time": image_rt_summary_df,
    "103_difficulty_rt_correlations": image_rt_correlation_df
})

print("\n6. GÖRÜNTÜ ZORLUĞU VE TEPKİ SÜRESİ")
display(image_rt_summary_df.round(4))
display(image_rt_correlation_df.round(4))


# ============================================================
# 10–12. SOURCE COVERAGE AND CATEGORY-CONTROLLED DISTRIBUTIONS
# ============================================================
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

SOURCE_KEYS = ["dataset", "source_id", "category"]
source_coverage_df = image_difficulty_df.groupby(SOURCE_KEYS, observed=True).agg(
    image_count=("difficulty_score", "size"),
    condition_count=("condition_normalized", "nunique")
).reset_index()
source_coverage_df["expected_conditions"] = source_coverage_df["dataset"].map(
    {d: len(c) for d, c in CONDITION_ORDER.items()})
source_coverage_df["complete_coverage"] = source_coverage_df["condition_count"].eq(source_coverage_df["expected_conditions"])
source_coverage_df["repeated_source"] = source_coverage_df["condition_count"].gt(1)
print("Source groups:", len(source_coverage_df), "Repeated:", source_coverage_df["repeated_source"].sum(), "Complete:", source_coverage_df["complete_coverage"].sum())
print("Distributional comparisons; no paired-image inference.")

levels = np.arange(5) / 4
category_keys = ["dataset", "category"]
records, comparisons, endpoints = [], [], []
for (dataset, category), group in image_difficulty_df.groupby(category_keys, observed=True):
    conditions = CONDITION_ORDER[dataset]
    distributions = {}
    means = []
    for condition in conditions:
        subset = group.loc[group["condition_normalized"].eq(condition)]
        assert not subset.empty, (dataset, category, condition)
        counts = subset["difficulty_score"].value_counts().reindex(levels, fill_value=0).to_numpy()
        distributions[condition] = counts / counts.sum()
        means.append(subset["human_accuracy"].mean())
    binary = dataset == "power-equalisation"
    records.append(dict(dataset=dataset, category=category, condition_count=len(conditions),
        reference_accuracy=means[0], final_accuracy=means[-1], accuracy_loss_pp=100*(means[0]-means[-1]),
        accuracy_auc=np.nan if binary else np.trapezoid(means, np.linspace(0,1,len(means))), is_binary=binary))
    def compare(a,b):
        p,q=distributions[a],distributions[b]
        return dict(dataset=dataset, category=category, previous_condition=a, condition_normalized=b,
            js_distance=float(jensenshannon(p,q,base=2)),
            wasserstein_distance=float(wasserstein_distance(levels,levels,u_weights=p,v_weights=q)),
            difficulty_change=float((q-p)@levels),
            **{f"change_level_{i}_pp":100*(q[i]-p[i]) for i in range(5)})
    comparisons.extend(compare(a,b) for a,b in zip(conditions[:-1],conditions[1:]))
    endpoints.append(compare(conditions[0],conditions[-1]))
category_image_robustness_df = pd.DataFrame(records)
difficulty_distribution_shift_df = pd.DataFrame(comparisons)
reference_final_category_df = pd.DataFrame(endpoints)
shift_metrics = ["js_distance", "wasserstein_distance", "difficulty_change"] + [f"change_level_{i}_pp" for i in range(5)]
distribution_shift_summary_df = difficulty_distribution_shift_df.groupby(
    ["dataset", "previous_condition", "condition_normalized"], observed=True)[shift_metrics].mean().reset_index().merge(
    condition_mapping_df, on=["dataset", "condition_normalized"], validate="one_to_one").sort_values(["dataset","condition_rank"])
category_robustness_summary_df = category_image_robustness_df.groupby("dataset", observed=True).agg(
    category_count=("category","size"), mean_accuracy_auc=("accuracy_auc","mean"),
    mean_loss_pp=("accuracy_loss_pp","mean"), valid_auc_count=("accuracy_auc","count")).reset_index()
difficulty_tables.update({
    "104_source_coverage": source_coverage_df,
    "105_category_image_robustness": category_image_robustness_df,
    "106_category_robustness_summary": category_robustness_summary_df,
    "107_difficulty_distribution_shift": difficulty_distribution_shift_df,
    "108_distribution_shift_summary": distribution_shift_summary_df,
    "109_reference_final_category_difficulty": reference_final_category_df})
display(category_robustness_summary_df.round(4))
assert len(category_image_robustness_df)==96
expected_transition_count = sum(len(conditions) - 1 for conditions in CONDITION_ORDER.values())
expected_category_comparisons = expected_transition_count * len(CATEGORY_ORDER)
assert len(difficulty_distribution_shift_df) == expected_category_comparisons, "Category comparison count mismatch."
assert len(distribution_shift_summary_df) == expected_transition_count, "Condition transition count mismatch."
print("Kategori kontrollü karşılaştırma:", len(difficulty_distribution_shift_df), "/", expected_category_comparisons)
print("Ardışık koşul karşılaştırması:", len(distribution_shift_summary_df), "/", expected_transition_count)
assert len(reference_final_category_df)==96
for frame in [difficulty_distribution_shift_df,reference_final_category_df]:
    assert frame[shift_metrics].notna().all().all()
    assert frame[["js_distance","wasserstein_distance"]].apply(lambda x:x.between(-1e-9,1+1e-9)).all().all()
    assert np.allclose(frame[[f"change_level_{i}_pp" for i in range(5)]].sum(axis=1),0)
# ============================================================

# %% Original notebook cell 131
# 13. EXTREME IMAGES & SYSTEMATIC ERRORS
# ============================================================

# All tied images are retained in the analytical tables.

hardest_images_df = image_difficulty_df.loc[
    image_difficulty_df["all_failed"]
].copy()

easiest_images_df = image_difficulty_df.loc[
    image_difficulty_df["all_correct"]
].copy()

unanimous_wrong_images_df = image_difficulty_df.loc[
    image_difficulty_df["unanimous_wrong"]
].copy()

unanimous_wrong_summary_df = (
    unanimous_wrong_images_df.groupby(
        ["dataset", "category", "majority_label"],
        observed=True
    )
    .size()
    .reset_index(name="image_count")
    .sort_values("image_count", ascending=False)
)

difficulty_tables.update({
    "110_hardest_images": hardest_images_df,
    "111_easiest_images": easiest_images_df,
    "112_unanimous_wrong_images": unanimous_wrong_images_df,
    "113_unanimous_wrong_summary": unanimous_wrong_summary_df
})

print("\n8. UÇ GÖRÜNTÜLER VE SİSTEMATİK HATALAR")
print("Hiç doğru tanınmayan:", len(hardest_images_df))
print("Herkesin doğru tanıdığı:", len(easiest_images_df))
print("Herkesin aynı yanlış nesneyi seçtiği:",
      len(unanimous_wrong_images_df))

display(unanimous_wrong_summary_df.head(15))


# ============================================================
# 14. HUMAN BENCHMARK TABLE
# ============================================================

human_benchmark_df = image_difficulty_df.drop(
    columns=["overall_group"]
).copy()

difficulty_tables["114_human_image_benchmark"] = (
    human_benchmark_df
)


# ============================================================
# 15. DATA INTEGRITY VALIDATION
# ============================================================

assert len(human_benchmark_df) == 7360

assert not human_benchmark_df.duplicated(
    IMAGE_KEYS
).any()

assert human_benchmark_df["human_trials"].sum() == 29440

assert (
    human_benchmark_df["correct_responses"].sum()
    == correct_count
)

assert (
    human_benchmark_df["no_response_count"].sum()
    == no_response_count
)

assert np.allclose(
    human_benchmark_df["difficulty_score"]
    + human_benchmark_df["human_accuracy"],
    1
)

assert human_benchmark_df["difficulty_level"].notna().all()

assert len(dataset_image_difficulty_df) == 6
assert len(condition_image_difficulty_df) == 41
assert len(category_image_difficulty_df) == 16
assert len(dataset_category_difficulty_df) == 96
assert len(condition_category_difficulty_df) == 656

for frame in [
    overall_difficulty_distribution_df,
    dataset_difficulty_distribution_df,
    condition_difficulty_distribution_df,
    category_difficulty_distribution_df,
    vote_summary_df
]:

    assert frame["image_count"].sum() == 7360

for frame in [
    overall_image_difficulty_df,
    dataset_image_difficulty_df,
    condition_image_difficulty_df,
    category_image_difficulty_df,
    dataset_category_difficulty_df,
    condition_category_difficulty_df
]:

    assert frame["image_count"].sum() == 7360
    assert frame["total_trials"].sum() == 29440

for metric in [
    "difficulty_score",
    "human_accuracy",
    "normalized_image_entropy",
    "normalized_answered_entropy",
    "pairwise_agreement",
    "answered_pairwise_agreement",
    "consensus_score"
]:

    assert human_benchmark_df[metric].dropna().between(
        -1e-9, 1 + 1e-9
    ).all()

assert (
    human_benchmark_df["majority_vote_correct"]
    == human_benchmark_df["majority_correct"]
).all()

assert not (
    human_benchmark_df["vote_tie"]
    & human_benchmark_df["strict_majority_exists"]
).any()

assert category_image_robustness_df.loc[category_image_robustness_df["is_binary"], "accuracy_auc"].isna().all()
assert category_image_robustness_df["accuracy_auc"].notna().sum() == 80
assert category_image_robustness_df["accuracy_auc"].dropna().between(0,1).all()
assert source_coverage_df["image_count"].sum() == 7360


assert (
    human_benchmark_df["image_valid_rt_count"].sum()
    == rt_analysis_df["rt_valid"].sum()
)

print("\nBAŞARILI: Görüntü bazlı veri bütünlüğü doğrulandı.")


# ============================================================

# %% Original notebook cell 132
# 16. VISUALIZATION HELPERS
# ============================================================

def draw_difficulty_distribution(
    frame, group_column, group_order,
    title, filename, label_map=None
):

    matrix = frame.pivot(
        index=group_column,
        columns="difficulty_level",
        values="image_pct"
    ).reindex(
        index=group_order,
        columns=DIFFICULTY_ORDER
    ).fillna(0)

    if label_map is not None:
        matrix.index = matrix.index.map(label_map)

    fig, ax = plt.subplots(
        figsize=(13, max(5, len(matrix) * .45))
    )

    matrix.plot(
        kind="barh",
        stacked=True,
        color=[
            DIFFICULTY_COLORS[level]
            for level in DIFFICULTY_ORDER
        ],
        ax=ax,
        width=.75
    )

    ax.set_xlim(0, 100)
    ax.set_xlabel("Image Distribution (%)")
    ax.set_ylabel("")
    ax.set_title(title)
    ax.invert_yaxis()

    ax.legend(
        title="Difficulty",
        loc="upper center",
        bbox_to_anchor=(.5, -.12),
        ncol=5
    )

    export_difficulty_figure(fig, filename)


def draw_image_condition_metric(
    metric, ylabel, title, filename, ylim=None
):

    fig, axes = plt.subplots(
        2, 3, figsize=(19, 10), sharey=True
    )

    for ax, dataset in zip(axes.flat, DATASET_ORDER):

        subset = condition_image_difficulty_df.loc[
            condition_image_difficulty_df["dataset"].eq(dataset)
        ].sort_values("condition_rank")

        ax.plot(
            subset["condition_rank"],
            subset[metric],
            marker="o",
            linewidth=2.2,
            color=DATASET_COLORS[dataset]
        )

        ax.set_xticks(subset["condition_rank"])
        ax.set_xticklabels(subset["condition_normalized"])
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_xlabel(CONDITION_PARAMETERS[dataset])
        ax.set_ylabel(ylabel)

        if ylim is not None:
            ax.set_ylim(*ylim)

    fig.suptitle(title, fontsize=19, fontweight="bold")

    export_difficulty_figure(fig, filename)


# ============================================================

# %% Original notebook cell 133
# 17. DIFFICULTY VISUALIZATIONS
# ============================================================

# Figure 73 — Overall Difficulty Distribution

plot_df = overall_difficulty_distribution_df.set_index(
    "difficulty_level"
).reindex(DIFFICULTY_ORDER).reset_index()

fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.bar(
    plot_df["difficulty_level"],
    plot_df["image_count"],
    color=[
        DIFFICULTY_COLORS[level]
        for level in DIFFICULTY_ORDER
    ]
)

ax.bar_label(
    bars,
    labels=[
        f"{int(n):,}\n({p:.1f}%)"
        for n, p in zip(
            plot_df["image_count"], plot_df["image_pct"]
        )
    ],
    padding=5
)

ax.set_ylim(0, plot_df["image_count"].max() * 1.2)
ax.set_ylabel("Image Count")
ax.set_title("Overall Human Perceptual Difficulty")

export_difficulty_figure(
    fig, "73_overall_image_difficulty"
)


# Figure 74 — Dataset Difficulty Distribution

draw_difficulty_distribution(
    dataset_difficulty_distribution_df,
    "dataset", DATASET_ORDER,
    "Image Difficulty Across Visual Distortions",
    "74_dataset_difficulty_distribution",
    DATASET_LABELS
)


# Figure 75 — Category Difficulty Distribution

category_difficulty_order = (
    category_image_difficulty_df.sort_values(
        "mean_difficulty"
    )["category"].tolist()
)

draw_difficulty_distribution(
    category_difficulty_distribution_df,
    "category", category_difficulty_order,
    "Perceptual Difficulty Across Object Categories",
    "75_category_difficulty_distribution"
)


# Figure 76 — Condition Difficulty Distribution

fig, axes = plt.subplots(
    2, 3, figsize=(20, 12), sharey=True
)

for ax, dataset in zip(axes.flat, DATASET_ORDER):

    subset = condition_difficulty_distribution_df.loc[
        condition_difficulty_distribution_df["dataset"].eq(
            dataset
        )
    ]

    matrix = subset.pivot(
        index="condition_normalized",
        columns="difficulty_level",
        values="image_pct"
    ).reindex(
        index=CONDITION_ORDER[dataset],
        columns=DIFFICULTY_ORDER
    ).fillna(0)

    matrix.plot(
        kind="bar", stacked=True,
        color=[
            DIFFICULTY_COLORS[level]
            for level in DIFFICULTY_ORDER
        ],
        legend=False,
        ax=ax
    )

    ax.set_ylim(0, 100)
    ax.set_title(DATASET_LABELS[dataset])
    ax.set_xlabel(CONDITION_PARAMETERS[dataset])
    ax.set_ylabel("Image Distribution (%)")
    ax.tick_params(axis="x", rotation=0)

handles, labels = axes.flat[0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="upper center",
    bbox_to_anchor=(.5, .94),
    ncol=5
)

fig.suptitle(
    "Difficulty Distribution Across Distortion Conditions",
    fontsize=19, fontweight="bold"
)

fig.subplots_adjust(top=.84)

export_difficulty_figure(
    fig, "76_condition_difficulty_distribution"
)


# Figure 77 — Condition Mean Difficulty

draw_image_condition_metric(
    "mean_difficulty_pct",
    "Mean Difficulty (%)",
    "Perceptual Difficulty Across Distortion Conditions",
    "77_condition_mean_difficulty",
    (0, 100)
)


# Figure 78 — Dataset × Category Difficulty

matrix = dataset_category_difficulty_df.pivot(
    index="category",
    columns="dataset",
    values="mean_difficulty_pct"
).reindex(
    index=CATEGORY_ORDER,
    columns=DATASET_ORDER
)

matrix.columns = [DATASET_LABELS[d] for d in DATASET_ORDER]

fig, ax = plt.subplots(figsize=(12, 10))

sns.heatmap(
    matrix,
    annot=True, fmt=".1f",
    cmap="YlOrRd",
    vmin=0, vmax=100,
    linewidths=.4,
    cbar_kws={"label": "Mean Difficulty (%)"},
    ax=ax
)

ax.set_title("Dataset and Category Perceptual Difficulty")

export_difficulty_figure(
    fig, "78_dataset_category_difficulty"
)


# ============================================================

# %% Original notebook cell 134
# 18. CONSENSUS & ENTROPY VISUALIZATIONS
# ============================================================

# Figure 79 — Entropy by Difficulty

fig, ax = plt.subplots(figsize=(12, 6))

sns.boxplot(
    data=image_difficulty_df,
    x="difficulty_level",
    y="normalized_image_entropy",
    order=DIFFICULTY_ORDER,
    hue="difficulty_level",
    palette=DIFFICULTY_COLORS,
    legend=False,
    ax=ax
)

ax.set_ylim(-.05, 1.05)
ax.set_xlabel("Difficulty Level")
ax.set_ylabel("Normalized Image Entropy")
ax.set_title("Response Uncertainty by Image Difficulty")

export_difficulty_figure(
    fig, "79_difficulty_entropy"
)


# Figure 80 — Pairwise Agreement by Difficulty

fig, ax = plt.subplots(figsize=(12, 6))

sns.boxplot(
    data=image_difficulty_df,
    x="difficulty_level",
    y="pairwise_agreement",
    order=DIFFICULTY_ORDER,
    hue="difficulty_level",
    palette=DIFFICULTY_COLORS,
    legend=False,
    ax=ax
)

ax.set_ylim(-.05, 1.05)
ax.set_xlabel("Difficulty Level")
ax.set_ylabel("Pairwise Agreement")
ax.set_title("Human Agreement Across Difficulty Levels")

export_difficulty_figure(
    fig, "80_difficulty_agreement"
)


# Figure 81 — Condition Entropy

draw_image_condition_metric(
    "mean_entropy",
    "Mean Normalized Entropy",
    "Image-Level Uncertainty Across Conditions",
    "81_condition_image_entropy",
    (0, 1.05)
)


# Figure 82 — Condition Agreement

draw_image_condition_metric(
    "mean_agreement",
    "Mean Pairwise Agreement",
    "Human Agreement Across Distortion Conditions",
    "82_condition_human_agreement",
    (0, 1.05)
)


# Figure 83 — Majority Vote Outcomes

plot_df = vote_summary_df.sort_values("image_count")

fig, ax = plt.subplots(figsize=(12, 7))

bars = ax.barh(
    plot_df["vote_status"],
    plot_df["image_count"],
    color="#2563EB"
)

ax.bar_label(bars, padding=4)
ax.set_xlim(0, plot_df["image_count"].max() * 1.15)
ax.set_xlabel("Image Count")
ax.set_title("Human Voting and Consensus Outcomes")

export_difficulty_figure(
    fig, "83_majority_vote_outcomes"
)


# Figure 84 — Unanimous Wrong Responses

draw_image_condition_metric(
    "unanimous_wrong_pct",
    "Unanimously Wrong Images (%)",
    "Systematic Human Errors Across Conditions",
    "84_condition_unanimous_wrong"
)


# ============================================================

# %% Original notebook cell 135
# 19. REACTION TIME VISUALIZATIONS
# ============================================================

# Figure 85 — Difficulty vs Reaction Time

fig, ax = plt.subplots(figsize=(12, 7))

sns.boxplot(
    data=image_difficulty_df,
    x="difficulty_level",
    y="image_median_rt",
    order=DIFFICULTY_ORDER,
    hue="difficulty_level",
    palette=DIFFICULTY_COLORS,
    legend=False,
    ax=ax
)

ax.set_xlabel("Image Difficulty")
ax.set_ylabel(RT_LABEL)
ax.set_title("Image Difficulty and Human Reaction Time")

export_difficulty_figure(
    fig, "85_image_difficulty_reaction_time"
)


# Figure 86 — RT Correlations

plot_df = image_rt_correlation_df.loc[
    image_rt_correlation_df["rt_metric"].eq("image_median_rt")
].copy()

plot_df["dataset_label"] = plot_df["dataset"].map(
    DATASET_LABELS
).fillna(plot_df["dataset"])

plot_df = plot_df.melt(
    id_vars="dataset_label",
    value_vars=["pearson_r", "spearman_rho"],
    var_name="correlation",
    value_name="coefficient"
)

fig, ax = plt.subplots(figsize=(13, 7))

sns.barplot(
    data=plot_df,
    x="dataset_label",
    y="coefficient",
    hue="correlation",
    palette=["#2563EB", "#0D9488"],
    errorbar=None,
    ax=ax
)

ax.axhline(0, color="#334155", linewidth=1)
ax.set_ylim(-1, 1)
ax.set_xlabel("")
ax.set_ylabel("Correlation Coefficient")
ax.set_title("Image Difficulty–Reaction Time Correlations")
ax.tick_params(axis="x", rotation=25)

export_difficulty_figure(
    fig, "86_image_difficulty_rt_correlations"
)


# ============================================================
# 20. CATEGORY ROBUSTNESS AND DISTRIBUTION SHIFT
# ============================================================
fig, ax = plt.subplots(figsize=(12,7))
plot_df = category_image_robustness_df.dropna(subset=["accuracy_auc"])
sns.boxplot(data=plot_df,x="dataset",y="accuracy_auc",ax=ax)
ax.set_title("Category-controlled rank-based accuracy AUC")
ax.set_ylim(0,1)
export_difficulty_figure(fig,"87_category_robustness_auc")

for number, metric, label in [(88,"js_distance","Jensen–Shannon distance"),(89,"wasserstein_distance","Wasserstein distance")]:
    fig, axes = plt.subplots(2,3,figsize=(19,10),sharey=True)
    for ax,dataset in zip(axes.flat,DATASET_ORDER):
        subset=distribution_shift_summary_df.loc[distribution_shift_summary_df["dataset"].eq(dataset)]
        assert not subset.empty
        ax.bar(subset["condition_rank"],subset[metric],color=DATASET_COLORS[dataset])
        ax.set_xticks(subset["condition_rank"],subset["condition_normalized"])
        ax.set_title(DATASET_LABELS[dataset]); ax.set_ylabel(label); ax.set_ylim(0,1)
    fig.suptitle(label+" — adjacent conditions, category mean")
    export_difficulty_figure(fig,f"{number}_{metric}")

fig,ax=plt.subplots(figsize=(12,8))
matrix=reference_final_category_df.pivot(index="category",columns="dataset",values="difficulty_change").reindex(index=CATEGORY_ORDER,columns=DATASET_ORDER)
sns.heatmap(matrix*100,annot=True,fmt=".1f",cmap="RdBu_r",center=0,vmin=-100,vmax=100,ax=ax,cbar_kws={"label":"Difficulty change (pp)"})
ax.set_title("Final minus reference difficulty — different images, same category")
export_difficulty_figure(fig,"90_reference_final_category_difficulty")
# ============================================================

# %% Original notebook cell 136
# 21. VISUAL SAMPLE GALLERIES
# ============================================================

gallery_records = []


def draw_image_gallery(
    frame, group_column, group_order,
    samples_per_group, title, filename
):

    fig, axes = plt.subplots(
        len(group_order),
        samples_per_group,
        figsize=(samples_per_group * 3.2, len(group_order) * 3.5),
        squeeze=False
    )

    for row_index, group in enumerate(group_order):

        subset = frame.loc[
            frame[group_column].eq(group)
        ].sort_values(IMAGE_KEYS)

        sample = subset.sample(
            n=min(samples_per_group, len(subset)),
            random_state=SEED
        )

        for ax in axes[row_index]:
            ax.axis("off")

        for column_index, (_, item) in enumerate(
            sample.iterrows()
        ):

            ax = axes[row_index, column_index]

            with Image.open(item["image_path"]) as image:
                ax.imshow(image.convert("RGB"))

            ax.set_title(
                f"{item['category']} | "
                f"{item['correct_responses']}/4 correct\n"
                f"{item['dataset']} — "
                f"{item['condition_normalized']}",
                fontsize=9
            )

            gallery_records.append({
                "gallery": filename,
                "group": str(group),
                "dataset": item["dataset"],
                "source_id": item["source_id"],
                "category": item["category"],
                "condition_normalized": item[
                    "condition_normalized"
                ],
                "image_path": item["image_path"],
                "correct_responses": item["correct_responses"],
                "difficulty_level": item["difficulty_level"]
            })

        axes[row_index, 0].text(
            -.08, .5, str(group),
            transform=axes[row_index, 0].transAxes,
            rotation=90,
            va="center", ha="right",
            fontsize=11, fontweight="bold"
        )

    fig.suptitle(title, fontsize=19, fontweight="bold")

    export_difficulty_figure(fig, filename)


# Figure 91 — All Difficulty Levels

draw_image_gallery(
    image_difficulty_df,
    "difficulty_level",
    DIFFICULTY_ORDER,
    5,
    "Visual Examples of Human Perceptual Difficulty",
    "91_difficulty_sample_gallery"
)


# Figure 92 — Hardest Images Across Datasets

draw_image_gallery(
    hardest_images_df,
    "dataset",
    DATASET_ORDER,
    4,
    "Images Not Recognized by Any Human Observer",
    "92_hardest_image_gallery"
)


# Figure 93 — Easiest Images Across Datasets

draw_image_gallery(
    easiest_images_df,
    "dataset",
    DATASET_ORDER,
    4,
    "Images Recognized by All Human Observers",
    "93_easiest_image_gallery"
)


# Figure 94 — Unanimous Wrong Recognition

draw_image_gallery(
    unanimous_wrong_images_df,
    "dataset",
    DATASET_ORDER,
    3,
    "Examples of Unanimous Incorrect Recognition",
    "94_unanimous_wrong_gallery"
)

gallery_manifest_df = pd.DataFrame(gallery_records)

difficulty_tables["115_image_gallery_manifest"] = (
    gallery_manifest_df
)


# ============================================================

# %% Original notebook cell 137
# 22. CATEGORY-CONTROLLED CONDITION GALLERY
# ============================================================
fig, axes = plt.subplots(6,8,figsize=(24,19),squeeze=False)
source_gallery_records=[]
for row_index,dataset in enumerate(DATASET_ORDER):
    category=CATEGORY_ORDER[row_index % len(CATEGORY_ORDER)]
    for ax in axes[row_index]: ax.axis("off")
    for column_index,condition in enumerate(CONDITION_ORDER[dataset]):
        candidates=image_difficulty_df.loc[image_difficulty_df["dataset"].eq(dataset)&image_difficulty_df["category"].eq(category)&image_difficulty_df["condition_normalized"].eq(condition)].sort_values(IMAGE_KEYS)
        assert not candidates.empty
        item=candidates.sample(n=1,random_state=SEED).iloc[0]
        ax=axes[row_index,column_index]
        with Image.open(item["image_path"]) as image: ax.imshow(image.convert("RGB"))
        ax.set_title(f"{condition} | {item['correct_responses']}/4 correct",fontsize=10)
        source_gallery_records.append({k:item[k] for k in IMAGE_KEYS+["image_path","human_accuracy"]})
    axes[row_index,0].set_ylabel(f"{DATASET_LABELS[dataset]} / {category}")
    axes[row_index,0].text(-.08,.5,f"{DATASET_LABELS[dataset]} / {category}",transform=axes[row_index,0].transAxes,rotation=90,va="center",ha="right")
fig.suptitle("Same category across conditions — different source images")
export_difficulty_figure(fig,"95_category_condition_gallery")
source_gallery_manifest_df=pd.DataFrame(source_gallery_records)
assert len(source_gallery_manifest_df)==41
difficulty_tables["116_category_condition_gallery_manifest"]=source_gallery_manifest_df
# ============================================================

# 23. EXPORT TABLES & VERIFY OUTPUT FILES
# ============================================================

for filename, frame in difficulty_tables.items():
    save_table(frame, filename)

assert len(difficulty_tables) == 26
assert len(difficulty_figures) == 23

assert len(set(difficulty_figures)) == len(
    difficulty_figures
)

missing_difficulty_files = []

for filename in difficulty_tables:

    path = EDA_TABLES_DIR / f"{filename}.csv"

    if not path.is_file() or path.stat().st_size == 0:
        missing_difficulty_files.append(str(path))

for filename in difficulty_figures:

    for extension in ["png", "svg"]:

        path = EDA_FIGURES_DIR / f"{filename}.{extension}"

        if not path.is_file() or path.stat().st_size == 0:
            missing_difficulty_files.append(str(path))

assert not missing_difficulty_files, missing_difficulty_files


# ============================================================
# 24. FINAL RESEARCH SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("VISUALLIMIT — GÖRÜNTÜ BAZLI ALGISAL ZORLUK ÖZETİ")
print("=" * 65)

print("\nVERİ BÜTÜNLÜĞÜ")
print("Toplam görüntü:", len(human_benchmark_df))
print("Toplam deney:", human_benchmark_df["human_trials"].sum())
print("Doğru yanıt:", human_benchmark_df["correct_responses"].sum())

print("\nALGISAL ZORLUK")

for level in DIFFICULTY_ORDER:

    count = int(
        human_benchmark_df["difficulty_level"].eq(level).sum()
    )

    print(
        level, ":", count,
        f"(%{count / len(human_benchmark_df) * 100:.2f})"
    )

print(
    "\nOrtalama zorluk:",
    round(human_benchmark_df["difficulty_score"].mean(), 4)
)

print(
    "Ortalama normalize entropi:",
    round(
        human_benchmark_df["normalized_image_entropy"].mean(), 4
    )
)

print(
    "Ortalama katılımcı uyumu:",
    round(human_benchmark_df["pairwise_agreement"].mean(), 4)
)

print(
    "Çoğunluğun doğru tanıdığı görüntü:",
    human_benchmark_df["majority_vote_correct"].sum()
)

print(
    "Çoğunluk kararı bulunan görüntü:",
    human_benchmark_df["strict_majority_exists"].sum()
)

print("Beraberlik:", human_benchmark_df["vote_tie"].sum())

print(
    "Oybirliğiyle yanlış tanınan:",
    human_benchmark_df["unanimous_wrong"].sum()
)

print("\nKAYNAK KAPSAMI VE DAĞILIMSAL ANALİZ")
print("Kaynak grubu:",len(source_coverage_df))
print("Tekrarlanan kaynak:",source_coverage_df["repeated_source"].sum())
print("Tam kapsam:",source_coverage_df["complete_coverage"].sum())
print("Kategori AUC:",category_image_robustness_df["accuracy_auc"].notna().sum())
print("Kategori kontrollü koşul karşılaştırması:",len(difficulty_distribution_shift_df))
print("Galeri görüntüsü:",len(source_gallery_manifest_df))

print("\nKAYDEDİLEN ÇIKTILAR")
print("Analiz tablosu:", len(difficulty_tables))
print("Grafik:", len(difficulty_figures))
print("Grafik dosyası:", len(difficulty_figures) * 2)

print(
    "Toplam çıktı dosyası:",
    len(difficulty_tables) + len(difficulty_figures) * 2
)

print("Eksik çıktı dosyası:", len(missing_difficulty_files))

print("\n" + "=" * 65)
print("BAŞARILI: Görüntü bazlı algısal zorluk analizi tamamlandı.")
print("=" * 65)
