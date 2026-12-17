# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 111
# VISUALLIMIT — Confusion Matrix & Systematic Error Analysis
# Final Revised Version

from itertools import combinations
from scipy.spatial.distance import jensenshannon

# ============================================================
# 1. ANALYSIS SETUP & DATA VALIDATION
# ============================================================

confusion_df = participant_df.copy()

NO_RESPONSE = "__no_response__"

TRUE_LABELS = list(CATEGORY_ORDER)
RESPONSE_LABELS = TRUE_LABELS + [NO_RESPONSE]
PLOT_RESPONSE_LABELS = TRUE_LABELS + ["No response"]

saved_tables = []
saved_figures = []


def export_table(frame, filename):
    save_table(frame, filename)
    saved_tables.append(filename)


def export_figure(fig, filename):
    save_figure(fig, filename)
    saved_figures.append(filename)


def validate_boolean(series, column_name):

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "1.0": True,
        "0.0": False
    }

    converted = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(mapping)
    )

    if converted.isna().any():
        raise ValueError(
            f"{column_name}: Invalid values: "
            f"{series[converted.isna()].unique()}"
        )

    return converted.astype(bool)


for column in ["is_correct", "no_response"]:

    original_dtype = confusion_df[column].dtype

    confusion_df[column] = validate_boolean(
        confusion_df[column], column
    )

    print(
        f"{column}: "
        f"{original_dtype} → {confusion_df[column].dtype}"
    )


confusion_df["true_label"] = (
    confusion_df["category"]
    .astype(str)
    .str.strip()
    .str.lower()
)

confusion_df["predicted_label"] = (
    confusion_df["response_label"]
    .astype("string")
    .str.strip()
    .str.lower()
)

assert confusion_df["predicted_label"].notna().all()

assert set(confusion_df["true_label"]).issubset(
    TRUE_LABELS
)

assert set(confusion_df["predicted_label"]).issubset(
    RESPONSE_LABELS
)

assert confusion_df["true_label"].eq(
    confusion_df["predicted_label"]
).eq(confusion_df["is_correct"]).all()

assert confusion_df["predicted_label"].eq(
    NO_RESPONSE
).eq(confusion_df["no_response"]).all()

assert not (
    confusion_df["is_correct"]
    & confusion_df["no_response"]
).any()

print("\n1. ANALİZ ORTAMI")
print("Toplam deney:", len(confusion_df))
print("Gerçek kategori:", len(TRUE_LABELS))
print("Yanıt kategorisi:", len(RESPONSE_LABELS))
print("Yanıtsız deney:", confusion_df["no_response"].sum())


# ============================================================

# %% Original notebook cell 112
# 2. CONFUSION MATRICES
# ============================================================

def create_confusion_matrix(frame):

    counts = pd.crosstab(
        frame["true_label"],
        frame["predicted_label"]
    ).reindex(
        index=TRUE_LABELS,
        columns=RESPONSE_LABELS,
        fill_value=0
    )

    normalized = counts.div(
        counts.sum(axis=1).replace(0, np.nan),
        axis=0
    ) * 100

    return counts, normalized


overall_cm, overall_cm_normalized = (
    create_confusion_matrix(confusion_df)
)

dataset_confusion_matrices = {
    dataset: create_confusion_matrix(subset)
    for dataset, subset in confusion_df.groupby(
        "dataset", observed=True
    )
}

condition_confusion_matrices = {
    (dataset, condition): create_confusion_matrix(subset)
    for (dataset, condition), subset in confusion_df.groupby(
        ["dataset", "condition_normalized"],
        observed=True
    )
}

assert overall_cm.shape == (16, 17)
assert len(dataset_confusion_matrices) == 6
assert len(condition_confusion_matrices) == 41

print("\n2. GENEL CONFUSION MATRIX")
display(overall_cm)

print("\nNormalize edilmiş Confusion Matrix (%)")
display(overall_cm_normalized.round(2))


# ============================================================
# 3. REUSABLE ANALYSIS FUNCTIONS
# ============================================================

def safe_divide(numerator, denominator):

    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)

    numerator, denominator = np.broadcast_arrays(
        numerator, denominator
    )

    return np.divide(
        numerator,
        denominator,
        out=np.full(numerator.shape, np.nan),
        where=denominator != 0
    )


def confusion_to_long(counts, normalized, metadata):

    result = pd.DataFrame({
        "true_label": np.repeat(
            TRUE_LABELS, len(RESPONSE_LABELS)
        ),
        "predicted_label": np.tile(
            RESPONSE_LABELS, len(TRUE_LABELS)
        ),
        "response_count": counts.to_numpy().ravel(),
        "response_pct": normalized.to_numpy().ravel()
    })

    result["is_correct"] = result["true_label"].eq(
        result["predicted_label"]
    )

    result["is_no_response"] = result[
        "predicted_label"
    ].eq(NO_RESPONSE)

    return result.assign(**metadata)


def calculate_classification_metrics(counts, metadata):

    matrix = counts[TRUE_LABELS].to_numpy()

    tp = np.diag(matrix)
    support = counts.sum(axis=1).to_numpy()
    predicted = matrix.sum(axis=0)

    fn = support - tp
    fp = predicted - tp
    tn = counts.to_numpy().sum() - tp - fn - fp

    return pd.DataFrame({
        "category": TRUE_LABELS,
        "support": support,
        "predicted_count": predicted,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "f1_score": safe_divide(
            2 * tp, 2 * tp + fp + fn
        ),
        "specificity": safe_divide(tn, tn + fp)
    }).assign(**metadata)


def calculate_error_pairs(counts, metadata):

    matrix = counts[TRUE_LABELS].to_numpy()

    rows, columns = np.where(
        ~np.eye(len(TRUE_LABELS), dtype=bool)
    )

    errors = matrix[rows, columns]

    total_trials = counts.sum(axis=1).to_numpy()

    incorrect_answers = (
        matrix.sum(axis=1) - np.diag(matrix)
    )

    labels = np.asarray(TRUE_LABELS)

    return pd.DataFrame({
        "true_category": labels[rows],
        "predicted_category": labels[columns],
        "error_count": errors,
        "total_true_trials": total_trials[rows],
        "incorrect_answer_count": incorrect_answers[rows],
        "confusion_rate_pct": safe_divide(
            errors, total_trials[rows]
        ) * 100,
        "share_of_category_errors_pct": safe_divide(
            errors, incorrect_answers[rows]
        ) * 100
    }).assign(**metadata)


def calculate_confusion_asymmetry(counts, metadata):

    matrix = counts[TRUE_LABELS].to_numpy()

    rows, columns = np.triu_indices(
        len(TRUE_LABELS), k=1
    )

    totals = counts.sum(axis=1).to_numpy()

    ab = matrix[rows, columns]
    ba = matrix[columns, rows]

    ab_rate = safe_divide(ab, totals[rows]) * 100
    ba_rate = safe_divide(ba, totals[columns]) * 100

    difference = ab_rate - ba_rate

    labels = np.asarray(TRUE_LABELS)

    return pd.DataFrame({
        "category_a": labels[rows],
        "category_b": labels[columns],
        "a_to_b_count": ab,
        "b_to_a_count": ba,
        "a_to_b_rate_pct": ab_rate,
        "b_to_a_rate_pct": ba_rate,
        "total_pair_errors": ab + ba,
        "asymmetry_pp": difference,
        "absolute_asymmetry_pp": np.abs(difference)
    }).assign(**metadata)


def calculate_response_bias(counts, metadata):

    true_counts = counts.sum(axis=1).to_numpy()

    answered_matrix = counts[TRUE_LABELS].to_numpy()

    response_counts = answered_matrix.sum(axis=0)
    answered_true_counts = answered_matrix.sum(axis=1)

    total_count = true_counts.sum()
    answered_count = response_counts.sum()

    true_share = safe_divide(
        true_counts, total_count
    ) * 100

    answered_true_share = safe_divide(
        answered_true_counts, answered_count
    ) * 100

    response_share = safe_divide(
        response_counts, answered_count
    ) * 100

    return pd.DataFrame({
        "category": TRUE_LABELS,
        "true_count": true_counts,
        "response_count": response_counts,
        "true_share_pct": true_share,
        "answered_true_share_pct": answered_true_share,
        "response_share_pct": response_share,
        "response_bias_pp": (
            response_share - answered_true_share
        ),
        "response_bias_ratio": safe_divide(
            response_share, answered_true_share
        )
    }).assign(**metadata)


def shannon_entropy(counts):

    values = np.asarray(counts, dtype=float)
    values = values[values > 0]

    if values.size == 0:
        return np.nan

    probabilities = values / values.sum()

    return float(
        -np.sum(
            probabilities * np.log2(probabilities)
        )
    )


def calculate_response_entropy(counts, metadata):

    records = []

    for category in TRUE_LABELS:

        all_responses = counts.loc[
            category, RESPONSE_LABELS
        ].to_numpy()

        answered_responses = counts.loc[
            category, TRUE_LABELS
        ].to_numpy()

        incorrect_responses = counts.loc[
            category,
            [c for c in TRUE_LABELS if c != category]
        ].to_numpy()

        all_entropy = shannon_entropy(all_responses)
        answered_entropy = shannon_entropy(
            answered_responses
        )
        error_entropy = shannon_entropy(
            incorrect_responses
        )

        records.append({
            **metadata,
            "category": category,
            "total_trials": int(all_responses.sum()),
            "answered_trials": int(
                answered_responses.sum()
            ),
            "incorrect_answer_count": int(
                incorrect_responses.sum()
            ),
            "response_entropy_bits": all_entropy,
            "answered_entropy_bits": answered_entropy,
            "error_entropy_bits": error_entropy,
            "normalized_response_entropy": (
                all_entropy / np.log2(17)
            ),
            "normalized_answered_entropy": (
                answered_entropy / np.log2(16)
            ),
            "normalized_error_entropy": (
                error_entropy / np.log2(15)
            )
        })

    return pd.DataFrame(records)


# Apply each method at all three analysis levels.

def run_multilevel_analysis(function, use_normalized=False):

    def apply(matrix_pair, metadata):

        counts, normalized = matrix_pair

        if use_normalized:
            return function(
                counts, normalized, metadata
            )

        return function(counts, metadata)

    overall = apply(
        (overall_cm, overall_cm_normalized),
        {"analysis_level": "Overall"}
    )

    dataset_level = pd.concat([
        apply(pair, {"dataset": dataset})
        for dataset, pair
        in dataset_confusion_matrices.items()
    ], ignore_index=True)

    condition_level = pd.concat([
        apply(
            pair,
            {
                "dataset": dataset,
                "condition_normalized": condition
            }
        )
        for (dataset, condition), pair
        in condition_confusion_matrices.items()
    ], ignore_index=True).merge(
        condition_mapping_df,
        on=["dataset", "condition_normalized"],
        validate="many_to_one"
    )

    return overall, dataset_level, condition_level


# ============================================================

# %% Original notebook cell 113
# 4. MULTILEVEL ANALYSIS TABLES
# ============================================================

(
    overall_confusion_long_df,
    dataset_confusion_long_df,
    condition_confusion_long_df
) = run_multilevel_analysis(
    confusion_to_long, use_normalized=True
)

(
    overall_classification_df,
    dataset_classification_df,
    condition_classification_df
) = run_multilevel_analysis(
    calculate_classification_metrics
)

(
    overall_error_pairs_df,
    dataset_error_pairs_df,
    condition_error_pairs_df
) = run_multilevel_analysis(
    calculate_error_pairs
)

(
    overall_asymmetry_df,
    dataset_asymmetry_df,
    condition_asymmetry_df
) = run_multilevel_analysis(
    calculate_confusion_asymmetry
)

(
    overall_response_bias_df,
    dataset_response_bias_df,
    condition_response_bias_df
) = run_multilevel_analysis(
    calculate_response_bias
)

(
    overall_entropy_df,
    dataset_entropy_df,
    condition_entropy_df
) = run_multilevel_analysis(
    calculate_response_entropy
)

overall_error_pairs_df = (
    overall_error_pairs_df.sort_values(
        "error_count", ascending=False
    ).reset_index(drop=True)
)

overall_asymmetry_df = (
    overall_asymmetry_df.sort_values(
        "absolute_asymmetry_pp", ascending=False
    ).reset_index(drop=True)
)


# ============================================================
# 5. MACRO & WEIGHTED CLASSIFICATION METRICS
# ============================================================

def summarize_classification(frame, metadata):

    support = frame["support"].to_numpy()
    result = dict(metadata)

    for metric in [
        "precision", "recall", "f1_score", "specificity"
    ]:

        values = frame[metric].to_numpy()
        valid = np.isfinite(values)

        result[f"macro_{metric}"] = (
            values[valid].mean()
            if valid.any() else np.nan
        )

        result[f"weighted_{metric}"] = (
            np.average(
                values[valid],
                weights=support[valid]
            )
            if support[valid].sum() > 0
            else np.nan
        )

        result[f"defined_{metric}_classes"] = int(
            valid.sum()
        )

    result["accuracy"] = (
        frame["true_positive"].sum()
        / frame["support"].sum()
    )

    return result


classification_summary_df = pd.DataFrame([
    summarize_classification(
        overall_classification_df,
        {"dataset": "Overall"}
    )
] + [
    summarize_classification(
        subset, {"dataset": dataset}
    )
    for dataset, subset
    in dataset_classification_df.groupby(
        "dataset", observed=True
    )
])

print("\n3. KATEGORİ BAZLI SINIFLANDIRMA METRİKLERİ")

display(
    overall_classification_df[[
        "category", "support", "precision",
        "recall", "f1_score", "specificity"
    ]].sort_values(
        "f1_score", ascending=False
    ).round(4)
)

print("\n4. GENEL SINIFLANDIRMA ÖZETİ")
display(classification_summary_df.round(4))

print("\n5. EN SIK KARŞILAŞILAN 15 ALGISAL HATA")
display(overall_error_pairs_df.head(15).round(4))

print("\n6. EN YÜKSEK ASİMETRİK KARIŞTIRILMALAR")
display(overall_asymmetry_df.head(10).round(4))

print("\n7. YANIT SEÇME EĞİLİMİ")

display(
    overall_response_bias_df.sort_values(
        "response_bias_pp", ascending=False
    ).round(4)
)

print("\n8. KATEGORİ BAZLI YANIT BELİRSİZLİĞİ")

display(
    overall_entropy_df.sort_values(
        "normalized_answered_entropy",
        ascending=False
    ).round(4)
)


# ============================================================

# %% Original notebook cell 114
# 6. CONDITION-LEVEL ENTROPY
# ============================================================

entropy_summary_df = (
    condition_entropy_df.groupby(
        ["dataset", "condition_normalized"],
        observed=True
    )
    .agg(
        mean_response_entropy=(
            "normalized_response_entropy", "mean"
        ),
        mean_answered_entropy=(
            "normalized_answered_entropy", "mean"
        ),
        mean_error_entropy=(
            "normalized_error_entropy", "mean"
        ),
        valid_error_entropy_categories=(
            "normalized_error_entropy", "count"
        )
    )
    .reset_index()
    .merge(
        condition_mapping_df,
        on=["dataset", "condition_normalized"],
        validate="one_to_one"
    )
    .sort_values(["dataset", "condition_rank"])
)


# ============================================================
# 7. REFERENCE VS FINAL CONDITION
# ============================================================

reference_final_records = []

for dataset in DATASET_ORDER:

    reference_condition = CONDITION_ORDER[dataset][0]
    final_condition = CONDITION_ORDER[dataset][-1]

    _, reference_matrix = condition_confusion_matrices[
        (dataset, reference_condition)
    ]

    _, final_matrix = condition_confusion_matrices[
        (dataset, final_condition)
    ]

    difference = final_matrix - reference_matrix

    result = pd.DataFrame({
        "dataset": dataset,
        "reference_condition": reference_condition,
        "final_condition": final_condition,
        "true_category": np.repeat(
            TRUE_LABELS, len(RESPONSE_LABELS)
        ),
        "response_category": np.tile(
            RESPONSE_LABELS, len(TRUE_LABELS)
        ),
        "reference_rate_pct": (
            reference_matrix.to_numpy().ravel()
        ),
        "final_rate_pct": (
            final_matrix.to_numpy().ravel()
        ),
        "change_pp": difference.to_numpy().ravel()
    })

    result["is_correct"] = result[
        "true_category"
    ].eq(result["response_category"])

    result["is_no_response"] = result[
        "response_category"
    ].eq(NO_RESPONSE)

    reference_final_records.append(result)

reference_final_confusion_df = pd.concat(
    reference_final_records, ignore_index=True
)

print("\n9. BOZULMA SONRASI EN FAZLA ARTAN HATALAR")

display(
    reference_final_confusion_df.loc[
        ~reference_final_confusion_df["is_correct"]
        & ~reference_final_confusion_df["is_no_response"]
    ].sort_values(
        "change_pp", ascending=False
    ).head(15).round(4)
)


# ============================================================

# %% Original notebook cell 115
# 8. JENSEN–SHANNON DISTANCE
# ============================================================

def safe_js_distance(a, b):

    if a.sum() == 0 or b.sum() == 0:
        return np.nan

    return float(
        jensenshannon(a, b, base=2)
    )


distribution_shift_records = []

for dataset in DATASET_ORDER:

    reference_condition = CONDITION_ORDER[dataset][0]

    reference_counts, _ = condition_confusion_matrices[
        (dataset, reference_condition)
    ]

    for condition in CONDITION_ORDER[dataset]:

        current_counts, _ = condition_confusion_matrices[
            (dataset, condition)
        ]

        for category in TRUE_LABELS:

            reference = reference_counts.loc[
                category, RESPONSE_LABELS
            ].to_numpy(dtype=float)

            current = current_counts.loc[
                category, RESPONSE_LABELS
            ].to_numpy(dtype=float)

            error_labels = [
                c for c in TRUE_LABELS if c != category
            ]

            reference_errors = reference_counts.loc[
                category, error_labels
            ].to_numpy(dtype=float)

            current_errors = current_counts.loc[
                category, error_labels
            ].to_numpy(dtype=float)

            distribution_shift_records.append({
                "dataset": dataset,
                "condition_normalized": condition,
                "category": category,
                "response_js_distance": safe_js_distance(
                    reference, current
                ),
                "error_js_distance": safe_js_distance(
                    reference_errors, current_errors
                ),
                "reference_error_count": int(
                    reference_errors.sum()
                ),
                "current_error_count": int(
                    current_errors.sum()
                )
            })

confusion_shift_df = pd.DataFrame(
    distribution_shift_records
).merge(
    condition_mapping_df,
    on=["dataset", "condition_normalized"],
    validate="many_to_one"
)

confusion_shift_summary_df = (
    confusion_shift_df.groupby(
        ["dataset", "condition_normalized"],
        observed=True
    )
    .agg(
        mean_response_js_distance=(
            "response_js_distance", "mean"
        ),
        mean_error_js_distance=(
            "error_js_distance", "mean"
        ),
        valid_error_categories=(
            "error_js_distance", "count"
        )
    )
    .reset_index()
    .merge(
        condition_mapping_df,
        on=["dataset", "condition_normalized"],
        validate="one_to_one"
    )
    .sort_values(["dataset", "condition_rank"])
)


# ============================================================

# %% Original notebook cell 116
# 9. NO-RESPONSE ANALYSIS
# ============================================================

no_response_analysis_df = (
    confusion_df.groupby(
        ["dataset", "condition_normalized", "category"],
        observed=True
    )
    .agg(
        total_trials=("is_correct", "size"),
        no_response_count=("no_response", "sum"),
        correct_trials=("is_correct", "sum")
    )
    .reset_index()
)

no_response_analysis_df["answered_trials"] = (
    no_response_analysis_df["total_trials"]
    - no_response_analysis_df["no_response_count"]
)

no_response_analysis_df["no_response_pct"] = (
    safe_divide(
        no_response_analysis_df["no_response_count"],
        no_response_analysis_df["total_trials"]
    ) * 100
)

no_response_analysis_df["overall_accuracy_pct"] = (
    safe_divide(
        no_response_analysis_df["correct_trials"],
        no_response_analysis_df["total_trials"]
    ) * 100
)

no_response_analysis_df["answered_accuracy_pct"] = (
    safe_divide(
        no_response_analysis_df["correct_trials"],
        no_response_analysis_df["answered_trials"]
    ) * 100
)

no_response_analysis_df = no_response_analysis_df.merge(
    condition_mapping_df,
    on=["dataset", "condition_normalized"],
    validate="many_to_one"
)

no_response_condition_df = (
    no_response_analysis_df.groupby(
        ["dataset", "condition_normalized"],
        observed=True
    )
    .agg(
        total_trials=("total_trials", "sum"),
        no_response_count=("no_response_count", "sum")
    )
    .reset_index()
    .merge(
        condition_mapping_df,
        on=["dataset", "condition_normalized"],
        validate="one_to_one"
    )
)

no_response_condition_df["no_response_pct"] = (
    safe_divide(
        no_response_condition_df["no_response_count"],
        no_response_condition_df["total_trials"]
    ) * 100
)


# ============================================================

# %% Original notebook cell 117
# 10. DATA INTEGRITY VALIDATION — REVISED
# ============================================================

correct_mask = confusion_df["is_correct"].eq(True)

no_response_mask = confusion_df["no_response"].eq(True)

incorrect_mask = (
    confusion_df["is_correct"].eq(False)
    & confusion_df["no_response"].eq(False)
)

total_trials = len(confusion_df)
correct_count = int(correct_mask.sum())
incorrect_count = int(incorrect_mask.sum())
no_response_count = int(no_response_mask.sum())

total_failed = int(
    confusion_df["is_correct"].eq(False).sum()
)

matrix_correct = int(
    np.trace(overall_cm[TRUE_LABELS].to_numpy())
)

matrix_no_response = int(
    overall_cm[NO_RESPONSE].sum()
)

matrix_incorrect = int(
    overall_cm[TRUE_LABELS].to_numpy().sum()
    - matrix_correct
)

error_pair_count = int(
    overall_error_pairs_df["error_count"].sum()
)

confusion_validation_df = pd.DataFrame([
    {
        "control": "Total trials",
        "trial_level": total_trials,
        "matrix_level": int(
            overall_cm.to_numpy().sum()
        )
    },
    {
        "control": "Correct responses",
        "trial_level": correct_count,
        "matrix_level": matrix_correct
    },
    {
        "control": "Incorrect category responses",
        "trial_level": incorrect_count,
        "matrix_level": matrix_incorrect
    },
    {
        "control": "No response",
        "trial_level": no_response_count,
        "matrix_level": matrix_no_response
    },
    {
        "control": "Total failed trials",
        "trial_level": total_failed,
        "matrix_level": (
            matrix_incorrect + matrix_no_response
        )
    },
    {
        "control": "Error pair consistency",
        "trial_level": incorrect_count,
        "matrix_level": error_pair_count
    }
])

confusion_validation_df["difference"] = (
    confusion_validation_df["trial_level"]
    - confusion_validation_df["matrix_level"]
)

confusion_validation_df["status"] = np.where(
    confusion_validation_df["difference"].eq(0),
    "PASSED",
    "FAILED"
)

print("\n10. VERİ BÜTÜNLÜĞÜ KONTROLLERİ")
display(confusion_validation_df)

assert len(confusion_df) == len(human_trials_df)

assert correct_count == int(
    human_trials_df["is_correct"].sum()
)

assert (
    correct_count + incorrect_count + no_response_count
    == total_trials
)

assert (
    incorrect_count + no_response_count
    == total_failed
)

assert confusion_validation_df["status"].eq(
    "PASSED"
).all(), "Confusion Matrix validation failed."

assert len(overall_classification_df) == 16
assert len(dataset_classification_df) == 96
assert len(condition_classification_df) == 656

assert len(overall_error_pairs_df) == 240
assert len(dataset_error_pairs_df) == 1440
assert len(condition_error_pairs_df) == 9840

assert len(overall_asymmetry_df) == 120
assert len(dataset_asymmetry_df) == 720
assert len(condition_asymmetry_df) == 4920

assert len(condition_entropy_df) == 656
assert len(confusion_shift_df) == 656
assert len(no_response_analysis_df) == 656

assert len(reference_final_confusion_df) == 1632

for frame in [
    overall_confusion_long_df,
    dataset_confusion_long_df,
    condition_confusion_long_df
]:

    assert frame["response_count"].sum() == total_trials

for counts, normalized in (
    [(overall_cm, overall_cm_normalized)]
    + list(dataset_confusion_matrices.values())
    + list(condition_confusion_matrices.values())
):

    valid_rows = counts.sum(axis=1) > 0

    assert np.allclose(
        normalized.loc[valid_rows].sum(axis=1),
        100
    )

for frame in [
    overall_classification_df,
    dataset_classification_df,
    condition_classification_df
]:

    assert frame["support"].sum() == total_trials
    assert frame["true_positive"].sum() == correct_count

    for metric in [
        "precision", "recall", "f1_score", "specificity"
    ]:

        assert frame[metric].dropna().between(
            -1e-9, 1 + 1e-9
        ).all()

for frame in [
    overall_entropy_df,
    dataset_entropy_df,
    condition_entropy_df
]:

    for metric in [
        "normalized_response_entropy",
        "normalized_answered_entropy",
        "normalized_error_entropy"
    ]:

        assert frame[metric].dropna().between(
            -1e-9, 1 + 1e-9
        ).all()

for metric in [
    "response_js_distance",
    "error_js_distance"
]:

    assert confusion_shift_df[metric].dropna().between(
        -1e-9, 1 + 1e-9
    ).all()

assert np.allclose(
    confusion_shift_df.loc[
        confusion_shift_df["is_reference"],
        "response_js_distance"
    ],
    0
)

assert np.isclose(
    overall_response_bias_df["response_bias_pp"].sum(),
    0
)

assert (
    no_response_analysis_df["no_response_count"].sum()
    == no_response_count
)

assert (
    no_response_analysis_df["total_trials"].sum()
    == total_trials
)

assert (
    error_pair_count + no_response_count
    == total_failed
)

print("\nBAŞARILI: Tüm veri bütünlüğü kontrolleri tamamlandı.")


# ============================================================

# %% Original notebook cell 118
# 11. EXPORT ALL 25 ANALYSIS TABLES
# ============================================================

confusion_tables = {

    "66_overall_confusion_matrix":
        overall_confusion_long_df,

    "67_dataset_confusion_matrices":
        dataset_confusion_long_df,

    "68_condition_confusion_matrices":
        condition_confusion_long_df,

    "69_overall_classification_metrics":
        overall_classification_df,

    "70_dataset_classification_metrics":
        dataset_classification_df,

    "71_condition_classification_metrics":
        condition_classification_df,

    "72_classification_summary":
        classification_summary_df,

    "73_overall_error_pairs":
        overall_error_pairs_df,

    "74_dataset_error_pairs":
        dataset_error_pairs_df,

    "75_condition_error_pairs":
        condition_error_pairs_df,

    "76_overall_confusion_asymmetry":
        overall_asymmetry_df,

    "77_dataset_confusion_asymmetry":
        dataset_asymmetry_df,

    "78_condition_confusion_asymmetry":
        condition_asymmetry_df,

    "79_overall_response_bias":
        overall_response_bias_df,

    "80_dataset_response_bias":
        dataset_response_bias_df,

    "81_condition_response_bias":
        condition_response_bias_df,

    "82_overall_entropy":
        overall_entropy_df,

    "83_dataset_entropy":
        dataset_entropy_df,

    "84_condition_entropy":
        condition_entropy_df,

    "85_entropy_summary":
        entropy_summary_df,

    "86_reference_final_confusion":
        reference_final_confusion_df,

    "87_confusion_distribution_shift":
        confusion_shift_df,

    "88_confusion_shift_summary":
        confusion_shift_summary_df,

    "89_no_response_analysis":
        no_response_analysis_df,

    "90_confusion_validation_report":
        confusion_validation_df
}

for filename, frame in confusion_tables.items():
    export_table(frame, filename)

print("\nKaydedilen analiz tablosu:", len(saved_tables))


# ============================================================

# %% Original notebook cell 119
# 12. VISUALIZATION FUNCTIONS
# ============================================================

def draw_confusion_heatmap(
    ax, matrix, title,
    annotate=True, colorbar=True
):

    plot_matrix = matrix.copy()
    plot_matrix.columns = PLOT_RESPONSE_LABELS

    sns.heatmap(
        plot_matrix,
        annot=annotate,
        fmt=".1f",
        cmap="Blues",
        vmin=0,
        vmax=100,
        linewidths=.25,
        annot_kws={"fontsize": 7},
        cbar=colorbar,
        cbar_kws={"label": "Response Rate (%)"},
        ax=ax
    )

    ax.set_title(title)
    ax.set_xlabel("Human Response")
    ax.set_ylabel("True Category")
    ax.tick_params(axis="x", rotation=60)
    ax.tick_params(axis="y", rotation=0)


def draw_condition_metric(
    frame, metric, ylabel,
    title, filename, ylim=None
):

    fig, axes = plt.subplots(
        2, 3, figsize=(19, 10),
        sharey=True
    )

    for ax, dataset in zip(
        axes.flat, DATASET_ORDER
    ):

        subset = frame.loc[
            frame["dataset"] == dataset
        ].sort_values("condition_rank")

        ax.plot(
            subset["condition_rank"],
            subset[metric],
            marker="o",
            linewidth=2.2,
            color=DATASET_COLORS[dataset]
        )

        ax.set_xticks(subset["condition_rank"])

        ax.set_xticklabels(
            subset["condition_normalized"]
        )

        ax.set_title(DATASET_LABELS[dataset])
        ax.set_xlabel(CONDITION_PARAMETERS[dataset])
        ax.set_ylabel(ylabel)

        if ylim is not None:
            ax.set_ylim(*ylim)

    fig.suptitle(
        title, fontsize=19, fontweight="bold"
    )

    export_figure(fig, filename)


def draw_category_dataset_heatmap(
    frame, metric, title, filename,
    cmap="YlGnBu", vmin=None,
    vmax=None, center=None,
    colorbar_label=""
):

    matrix = frame.pivot(
        index="category",
        columns="dataset",
        values=metric
    ).reindex(
        index=TRUE_LABELS,
        columns=DATASET_ORDER
    )

    matrix.columns = [
        DATASET_LABELS[d] for d in DATASET_ORDER
    ]

    if center == 0 and vmin is None and vmax is None:

        limit = max(
            1,
            np.nanmax(np.abs(matrix.to_numpy()))
        )

        vmin, vmax = -limit, limit

    fig, ax = plt.subplots(figsize=(12, 10))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        center=center,
        linewidths=.5,
        cbar_kws={"label": colorbar_label},
        ax=ax
    )

    ax.set_title(title)
    ax.set_xlabel("Distortion Type")
    ax.set_ylabel("Object Category")

    export_figure(fig, filename)


# ============================================================

# %% Original notebook cell 120
# 13. CONFUSION MATRIX VISUALIZATIONS
# ============================================================

# Figure 57 — Overall Confusion Matrix

fig, ax = plt.subplots(figsize=(16, 13))

draw_confusion_heatmap(
    ax,
    overall_cm_normalized,
    "Overall Human Confusion Matrix (%)"
)

export_figure(fig, "57_overall_confusion_matrix")


# Figure 58 — Dataset Confusion Matrices

fig, axes = plt.subplots(
    2, 3, figsize=(25, 18)
)

for ax, dataset in zip(
    axes.flat, DATASET_ORDER
):

    _, normalized = dataset_confusion_matrices[
        dataset
    ]

    draw_confusion_heatmap(
        ax,
        normalized,
        DATASET_LABELS[dataset],
        annotate=False,
        colorbar=False
    )

fig.suptitle(
    "Human Confusion Patterns Across Distortions",
    fontsize=20,
    fontweight="bold"
)

export_figure(
    fig, "58_dataset_confusion_matrices"
)


# Figure 59 — All 41 Condition Matrices
# Six separate figures.

for dataset in DATASET_ORDER:

    conditions = CONDITION_ORDER[dataset]

    ncols = 4 if len(conditions) > 2 else 2

    nrows = int(
        np.ceil(len(conditions) / ncols)
    )

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(ncols * 6, nrows * 6),
        squeeze=False
    )

    for ax, condition in zip(
        axes.flat, conditions
    ):

        _, normalized = condition_confusion_matrices[
            (dataset, condition)
        ]

        draw_confusion_heatmap(
            ax,
            normalized,
            f"Condition: {condition}",
            annotate=False,
            colorbar=False
        )

    for ax in list(axes.flat)[len(conditions):]:
        ax.set_visible(False)

    fig.suptitle(
        f"{DATASET_LABELS[dataset]} — "
        "Condition Confusion Matrices",
        fontsize=19,
        fontweight="bold"
    )

    export_figure(
        fig,
        f"59_condition_confusion_{dataset}"
    )


# ============================================================

# %% Original notebook cell 121
# 14. CLASSIFICATION & ERROR VISUALIZATIONS
# ============================================================

# Figure 60 — Precision, Recall & F1

plot_metrics = overall_classification_df.melt(
    id_vars="category",
    value_vars=[
        "precision", "recall", "f1_score"
    ],
    var_name="metric",
    value_name="score"
)

fig, ax = plt.subplots(figsize=(16, 8))

sns.barplot(
    data=plot_metrics,
    x="category",
    y="score",
    hue="metric",
    palette=[
        "#2563EB", "#0D9488", "#7C3AED"
    ],
    errorbar=None,
    ax=ax
)

ax.set_ylim(0, 1.05)
ax.set_xlabel("Object Category")
ax.set_ylabel("Classification Score")
ax.set_title("Human Precision, Recall and F1-score")
ax.tick_params(axis="x", rotation=45)
ax.legend(title="Metric")

export_figure(fig, "60_classification_metrics")


# Figure 61 — Dataset × Category F1

draw_category_dataset_heatmap(
    dataset_classification_df,
    "f1_score",
    "Category F1-score Across Visual Distortions",
    "61_dataset_category_f1",
    vmin=0,
    vmax=1,
    colorbar_label="F1-score"
)


# Figure 62 — Most Frequent Errors

plot_errors = overall_error_pairs_df.head(20).copy()

plot_errors["error_pair"] = (
    plot_errors["true_category"]
    + " → "
    + plot_errors["predicted_category"]
)

plot_errors = plot_errors.sort_values("error_count")

fig, ax = plt.subplots(figsize=(12, 10))

bars = ax.barh(
    plot_errors["error_pair"],
    plot_errors["error_count"],
    color="#EA580C"
)

ax.bar_label(bars, padding=4)

ax.set_xlim(
    0,
    max(1, plot_errors["error_count"].max() * 1.15)
)

ax.set_xlabel("Incorrect Response Count")
ax.set_title("Most Frequent Human Recognition Errors")

export_figure(fig, "62_frequent_error_pairs")


# Figure 63 — Asymmetric Confusion Matrix

asymmetry_matrix = (
    overall_cm_normalized[TRUE_LABELS]
    - overall_cm_normalized[TRUE_LABELS].T
)

limit = max(
    1,
    np.abs(asymmetry_matrix.to_numpy()).max()
)

fig, ax = plt.subplots(figsize=(14, 11))

sns.heatmap(
    asymmetry_matrix,
    annot=True,
    fmt=".1f",
    cmap="RdBu_r",
    center=0,
    vmin=-limit,
    vmax=limit,
    linewidths=.3,
    annot_kws={"fontsize": 8},
    cbar_kws={
        "label": "Directional Difference (pp)"
    },
    ax=ax
)

ax.set_xlabel("Predicted Category")
ax.set_ylabel("True Category")
ax.set_title("Asymmetric Human Category Confusions")

export_figure(fig, "63_confusion_asymmetry")


# ============================================================

# %% Original notebook cell 122
# 15. RESPONSE BIAS & ENTROPY VISUALIZATIONS
# ============================================================

# Figure 64 — Overall Response Bias

plot_bias = overall_response_bias_df.sort_values(
    "response_bias_pp"
)

fig, ax = plt.subplots(figsize=(12, 8))

bars = ax.barh(
    plot_bias["category"],
    plot_bias["response_bias_pp"],
    color=[
        "#EA580C" if value > 0 else "#2563EB"
        for value in plot_bias["response_bias_pp"]
    ]
)

ax.bar_label(bars, fmt="%.2f", padding=4)
ax.axvline(0, color="#334155", linewidth=1)

ax.set_xlabel("Response Bias (Percentage Points)")
ax.set_title("Human Object Response Selection Bias")
ax.margins(x=.15)

export_figure(fig, "64_overall_response_bias")


# Figure 65 — Dataset Response Bias

draw_category_dataset_heatmap(
    dataset_response_bias_df,
    "response_bias_pp",
    "Response Selection Bias Across Distortions",
    "65_dataset_response_bias",
    cmap="RdBu_r",
    center=0,
    colorbar_label="Response Bias (pp)"
)


# Figure 66 — Category Entropy

plot_entropy = overall_entropy_df.melt(
    id_vars="category",
    value_vars=[
        "normalized_answered_entropy",
        "normalized_error_entropy"
    ],
    var_name="entropy_type",
    value_name="entropy"
)

plot_entropy["entropy_type"] = (
    plot_entropy["entropy_type"].map({
        "normalized_answered_entropy":
            "All Answered Trials",
        "normalized_error_entropy":
            "Incorrect Answers Only"
    })
)

fig, ax = plt.subplots(figsize=(16, 8))

sns.barplot(
    data=plot_entropy,
    x="category",
    y="entropy",
    hue="entropy_type",
    palette=["#2563EB", "#EA580C"],
    errorbar=None,
    ax=ax
)

ax.set_ylim(0, 1.05)
ax.set_ylabel("Normalized Shannon Entropy")
ax.set_xlabel("Object Category")
ax.set_title("Category Response and Error Uncertainty")
ax.tick_params(axis="x", rotation=45)
ax.legend()

export_figure(fig, "66_category_entropy")


# Figure 67 — Condition Response Entropy

draw_condition_metric(
    entropy_summary_df,
    "mean_answered_entropy",
    "Normalized Entropy",
    "Response Uncertainty Across Distortion Conditions",
    "67_condition_response_entropy",
    ylim=(0, 1.05)
)


# Figure 68 — Condition Error Entropy

draw_condition_metric(
    entropy_summary_df,
    "mean_error_entropy",
    "Normalized Error Entropy",
    "Incorrect Response Diversity Across Conditions",
    "68_condition_error_entropy",
    ylim=(0, 1.05)
)


# ============================================================

# %% Original notebook cell 123
# 16. DISTRIBUTION SHIFT VISUALIZATIONS
# ============================================================

# Figure 69 — Reference vs Final Condition

fig, axes = plt.subplots(
    2, 3, figsize=(25, 18)
)

for ax, dataset in zip(
    axes.flat, DATASET_ORDER
):

    subset = reference_final_confusion_df.loc[
        reference_final_confusion_df["dataset"]
        == dataset
    ]

    matrix = subset.pivot(
        index="true_category",
        columns="response_category",
        values="change_pp"
    ).reindex(
        index=TRUE_LABELS,
        columns=RESPONSE_LABELS
    )

    matrix.columns = PLOT_RESPONSE_LABELS

    sns.heatmap(
        matrix,
        cmap="RdBu_r",
        center=0,
        vmin=-100,
        vmax=100,
        annot=False,
        cbar=False,
        linewidths=.2,
        ax=ax
    )

    ax.set_title(DATASET_LABELS[dataset])
    ax.set_xlabel("Human Response")
    ax.set_ylabel("True Category")
    ax.tick_params(axis="x", rotation=60)

fig.suptitle(
    "Confusion Matrix Change: Final Minus Reference (pp)",
    fontsize=20,
    fontweight="bold"
)

export_figure(
    fig,
    "69_reference_final_confusion_change"
)


# Figure 70 — Response Distribution Shift

draw_condition_metric(
    confusion_shift_summary_df,
    "mean_response_js_distance",
    "Jensen–Shannon Distance",
    "Response Distribution Shift From Reference",
    "70_response_distribution_shift",
    ylim=(0, 1.05)
)


# Figure 71 — Error Distribution Shift

draw_condition_metric(
    confusion_shift_summary_df,
    "mean_error_js_distance",
    "Jensen–Shannon Distance",
    "Error Distribution Shift From Reference",
    "71_error_distribution_shift",
    ylim=(0, 1.05)
)


# Figure 72 — No Response Rate

draw_condition_metric(
    no_response_condition_df,
    "no_response_pct",
    "No Response Rate (%)",
    "Unanswered Trials Across Distortion Conditions",
    "72_condition_no_response"
)


# ============================================================

# %% Original notebook cell 124
# 17. FINAL OUTPUT VALIDATION
# ============================================================

assert len(saved_tables) == 25
assert len(saved_figures) == 21

assert len(set(saved_tables)) == len(saved_tables)
assert len(set(saved_figures)) == len(saved_figures)

missing_output_files = []

for filename in saved_tables:

    path = EDA_TABLES_DIR / f"{filename}.csv"

    if not path.is_file() or path.stat().st_size == 0:
        missing_output_files.append(str(path))

for filename in saved_figures:

    for extension in ["png", "svg"]:

        path = EDA_FIGURES_DIR / (
            f"{filename}.{extension}"
        )

        if not path.is_file() or path.stat().st_size == 0:
            missing_output_files.append(str(path))

assert not missing_output_files, (
    f"Missing output files: {missing_output_files}"
)


# ============================================================
# 18. FINAL RESEARCH SUMMARY
# ============================================================

best_f1 = overall_classification_df.loc[
    overall_classification_df["f1_score"].idxmax()
]

worst_f1 = overall_classification_df.loc[
    overall_classification_df["f1_score"].idxmin()
]

top_error = overall_error_pairs_df.iloc[0]

top_asymmetry = overall_asymmetry_df.iloc[0]

highest_bias = overall_response_bias_df.loc[
    overall_response_bias_df["response_bias_pp"].idxmax()
]

highest_entropy = overall_entropy_df.loc[
    overall_entropy_df[
        "normalized_answered_entropy"
    ].idxmax()
]

overall_summary = classification_summary_df.loc[
    classification_summary_df["dataset"] == "Overall"
].iloc[0]

print("\n" + "=" * 65)
print("VISUALLIMIT — ALGISAL HATA ANALİZİ ÖZETİ")
print("=" * 65)

print("\nVERİ BÜTÜNLÜĞÜ")

print("Toplam deney:", total_trials)
print("Doğru yanıt:", correct_count)
print("Yanlış kategori seçimi:", incorrect_count)
print("Yanıtsız deney:", no_response_count)
print("Toplam başarısız deney:", total_failed)

print("\nCONFUSION MATRIX")

print("Genel matris boyutu:", overall_cm.shape)
print("Veri seti matrisi:", len(dataset_confusion_matrices))
print("Koşul matrisi:", len(condition_confusion_matrices))

print(
    "Toplam matris:",
    1
    + len(dataset_confusion_matrices)
    + len(condition_confusion_matrices)
)

print("\nSINIFLANDIRMA PERFORMANSI")

print(
    "Accuracy (%):",
    round(overall_summary["accuracy"] * 100, 4)
)

print(
    "Macro Precision:",
    round(overall_summary["macro_precision"], 4)
)

print(
    "Macro Recall:",
    round(overall_summary["macro_recall"], 4)
)

print(
    "Macro F1:",
    round(overall_summary["macro_f1_score"], 4)
)

print(
    "\nEn yüksek F1-score:",
    best_f1["category"],
    round(best_f1["f1_score"], 4)
)

print(
    "En düşük F1-score:",
    worst_f1["category"],
    round(worst_f1["f1_score"], 4)
)

print("\nSİSTEMATİK ALGISAL HATALAR")

print(
    "En sık algısal hata:",
    top_error["true_category"],
    "→",
    top_error["predicted_category"],
    "| Adet:", top_error["error_count"]
)

print(
    "En yüksek yönsel karıştırılma farkı:",
    top_asymmetry["category_a"],
    "↔",
    top_asymmetry["category_b"],
    "| Fark:",
    round(
        top_asymmetry["absolute_asymmetry_pp"], 4
    ),
    "pp"
)

print(
    "En fazla tercih edilen kategori:",
    highest_bias["category"],
    "| Bias:",
    round(highest_bias["response_bias_pp"], 4),
    "pp"
)

print(
    "En yüksek yanıt belirsizliği:",
    highest_entropy["category"],
    "| Entropy:",
    round(
        highest_entropy["normalized_answered_entropy"],
        4
    )
)

print("\nKAYDEDİLEN ÇIKTILAR")

print("Analiz tablosu:", len(saved_tables))
print("Grafik:", len(saved_figures))
print("Grafik dosyası:", len(saved_figures) * 2)

print(
    "Toplam çıktı dosyası:",
    len(saved_tables) + len(saved_figures) * 2
)

print("Eksik çıktı dosyası:", len(missing_output_files))

print("\n" + "=" * 65)
print("BAŞARILI: Sistematik algısal hata analizi tamamlandı.")
print("=" * 65)
