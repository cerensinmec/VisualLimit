# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 312
# ============================================================
# INDEPENDENT METRIC VALIDATION AND HUMAN-AI ERROR ANALYSIS
# ============================================================

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import spearmanr
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)

metric_audit_start = time.perf_counter()

# ------------------------------------------------------------
# 1. ENVIRONMENT
# ------------------------------------------------------------

ERROR_ANALYSIS_DIR = AUDIT_DIR / "error_analysis"
ERROR_TABLE_DIR = ERROR_ANALYSIS_DIR / "tables"
ERROR_FIGURE_DIR = ERROR_ANALYSIS_DIR / "figures"

for directory in [ERROR_TABLE_DIR, ERROR_FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

error_categories = list(AI_CATEGORY_ORDER)
error_response_categories = error_categories + ["na"]
error_agents = list(COMPARISON_ORDER)

error_saved_figures = []

assert len(error_categories) == 16
assert len(error_response_categories) == 17
assert len(error_agents) == 6

# ------------------------------------------------------------
# 2. LOAD AND VALIDATE EXISTING DATA
# ------------------------------------------------------------

error_benchmark_df = ai_benchmark_df.copy()

error_predictions_df = pd.read_parquet(
    AI_PREDICTION_DIR / "all_model_predictions.parquet"
)

response_columns = [
    f"response_count_{category}"
    for category in error_response_categories
]

assert set(response_columns).issubset(
    error_benchmark_df.columns
)

assert len(error_benchmark_df) == 7360
assert len(error_predictions_df) == 36800

assert not error_benchmark_df.duplicated(IP_KEYS).any()

assert not error_predictions_df.duplicated(
    IP_KEYS + ["model"]
).any()

assert set(error_benchmark_df["category"]) == set(
    error_categories
)

assert set(
    error_predictions_df["predicted_category"]
).issubset(error_categories)

response_values = error_benchmark_df[
    response_columns
].to_numpy(dtype=np.float64)

assert np.isfinite(response_values).all()
assert (response_values >= 0).all()

assert np.equal(
    response_values,
    np.floor(response_values)
).all()

np.testing.assert_array_equal(
    response_values.sum(axis=1),
    error_benchmark_df["human_trials"].to_numpy()
)

category_index = {
    category: i
    for i, category in enumerate(error_categories)
}

true_indices = (
    error_benchmark_df["category"]
    .map(category_index)
    .to_numpy(dtype=int)
)

verified_correct = response_values[
    np.arange(len(error_benchmark_df)),
    true_indices
]

np.testing.assert_array_equal(
    verified_correct,
    error_benchmark_df["correct_responses"].to_numpy()
)

assert response_values.sum() == 29440
assert verified_correct.sum() == 17069

assert error_benchmark_df["response_count_na"].sum() == 178

print("Human trials:", int(response_values.sum()))
print("Verified correct responses:", int(verified_correct.sum()))
print("NA responses:", int(response_values[:, -1].sum()))
print("Missing responses: 0")

# ------------------------------------------------------------
# 3. NA RESPONSE AUDIT
# ------------------------------------------------------------

na_response_summary_df = (
    error_benchmark_df.groupby("dataset")
    .agg(
        images=("source_id", "size"),
        human_trials=("human_trials", "sum"),
        correct_responses=("correct_responses", "sum"),
        na_responses=("response_count_na", "sum")
    )
    .reset_index()
)

na_response_summary_df["na_rate_pct"] = (
    na_response_summary_df["na_responses"]
    / na_response_summary_df["human_trials"]
    * 100
)

na_response_summary_df["accuracy_all_trials_pct"] = (
    na_response_summary_df["correct_responses"]
    / na_response_summary_df["human_trials"]
    * 100
)

na_response_summary_df["accuracy_valid_responses_pct"] = (
    na_response_summary_df["correct_responses"]
    / (
        na_response_summary_df["human_trials"]
        - na_response_summary_df["na_responses"]
    )
    * 100
)

print("\nNA RESPONSE AUDIT")

display(na_response_summary_df.round(4))

# ------------------------------------------------------------
# 4. HUMAN CONFUSION MATRIX: 16 x 17
# ------------------------------------------------------------

human_confusion = (
    error_benchmark_df.groupby("category")[response_columns]
    .sum()
    .reindex(error_categories)
    .to_numpy(dtype=np.int64)
)

assert human_confusion.shape == (16, 17)
assert human_confusion.sum() == 29440
assert np.trace(human_confusion[:, :16]) == 17069
assert human_confusion[:, -1].sum() == 178

error_confusion_matrices = {
    "human": human_confusion
}

# ------------------------------------------------------------
# 5. MODEL CONFUSION MATRICES
# ------------------------------------------------------------

for model_name in AI_MODEL_CONFIGS:

    model_frame = error_predictions_df.loc[
        error_predictions_df["model"].eq(model_name)
    ]

    assert len(model_frame) == 7360

    matrix = confusion_matrix(
        model_frame["category"],
        model_frame["predicted_category"],
        labels=error_categories
    )

    independent_correct = (
        model_frame["category"]
        == model_frame["predicted_category"]
    ).astype(int)

    np.testing.assert_array_equal(
        independent_correct.to_numpy(),
        model_frame["correct"].to_numpy()
    )

    assert matrix.sum() == 7360
    assert np.trace(matrix) == independent_correct.sum()

    # Models do not produce NA responses.
    matrix = np.pad(
        matrix,
        ((0, 0), (0, 1)),
        constant_values=0
    )

    assert matrix.shape == (16, 17)

    error_confusion_matrices[model_name] = matrix

assert len(error_confusion_matrices) == 6

# ------------------------------------------------------------
# 6. INDEPENDENT METRIC CALCULATION
# ------------------------------------------------------------

def safe_metric_division(numerator, denominator):

    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator != 0
    )


def calculate_confusion_metrics(matrix):

    matrix = np.asarray(matrix, dtype=np.float64)

    assert matrix.shape == (16, 17)
    assert matrix.sum() > 0

    # Only the 16 actual object categories are scored.
    true_positive = np.diag(matrix[:, :16])

    # Support includes NA responses.
    support = matrix.sum(axis=1)

    predicted_count = matrix[:, :16].sum(axis=0)

    false_positive = predicted_count - true_positive

    # NA responses contribute to false negatives.
    false_negative = support - true_positive

    precision = safe_metric_division(
        true_positive,
        true_positive + false_positive
    )

    recall = safe_metric_division(
        true_positive,
        true_positive + false_negative
    )

    f1 = safe_metric_division(
        2 * precision * recall,
        precision + recall
    )

    class_metrics = pd.DataFrame({
        "category": error_categories,
        "support": support.astype(int),
        "predicted_count": predicted_count.astype(int),
        "true_positive": true_positive.astype(int),
        "false_positive": false_positive.astype(int),
        "false_negative": false_negative.astype(int),
        "na_responses": matrix[:, -1].astype(int),
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

    global_metrics = {
        "observations": int(matrix.sum()),
        "correct": int(true_positive.sum()),
        "na_responses": int(matrix[:, -1].sum()),
        "accuracy": float(
            true_positive.sum() / matrix.sum()
        ),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(
            recall[support > 0].mean()
        ),
        "weighted_f1": float(
            np.average(f1, weights=support)
        )
    }

    return global_metrics, class_metrics

# ------------------------------------------------------------
# 7. SYNTHETIC UNIT TESTS
# ------------------------------------------------------------

perfect_matrix = np.pad(
    np.eye(16, dtype=int) * 10,
    ((0, 0), (0, 1))
)

uniform_matrix = np.pad(
    np.ones((16, 16), dtype=int),
    ((0, 0), (0, 1))
)

wrong_matrix = np.pad(
    np.roll(np.eye(16, dtype=int) * 10, 1, axis=1),
    ((0, 0), (0, 1))
)

single_matrix = np.zeros((16, 17), dtype=int)
single_matrix[:, 0] = 10

na_only_matrix = np.zeros((16, 17), dtype=int)
na_only_matrix[:, -1] = 10

mixed_na_matrix = perfect_matrix.copy()
mixed_na_matrix[:, -1] = 10

perfect_metrics, _ = calculate_confusion_metrics(
    perfect_matrix
)

uniform_metrics, _ = calculate_confusion_metrics(
    uniform_matrix
)

wrong_metrics, _ = calculate_confusion_metrics(
    wrong_matrix
)

single_metrics, single_classes = calculate_confusion_metrics(
    single_matrix
)

na_metrics, _ = calculate_confusion_metrics(
    na_only_matrix
)

mixed_metrics, mixed_classes = calculate_confusion_metrics(
    mixed_na_matrix
)

metric_unit_tests = {
    "perfect_accuracy":
        np.isclose(perfect_metrics["accuracy"], 1),

    "perfect_macro_f1":
        np.isclose(perfect_metrics["macro_f1"], 1),

    "uniform_accuracy":
        np.isclose(uniform_metrics["accuracy"], 1 / 16),

    "uniform_macro_f1":
        np.isclose(uniform_metrics["macro_f1"], 1 / 16),

    "fully_wrong_accuracy":
        np.isclose(wrong_metrics["accuracy"], 0),

    "fully_wrong_macro_f1":
        np.isclose(wrong_metrics["macro_f1"], 0),

    "single_prediction_accuracy":
        np.isclose(single_metrics["accuracy"], 1 / 16),

    "zero_division_handling":
        np.isfinite(
            single_classes[
                ["precision", "recall", "f1"]
            ].to_numpy()
        ).all(),

    "all_na_accuracy":
        np.isclose(na_metrics["accuracy"], 0),

    "all_na_macro_f1":
        np.isclose(na_metrics["macro_f1"], 0),

    "mixed_na_accuracy":
        np.isclose(mixed_metrics["accuracy"], 0.5),

    "na_included_in_false_negatives":
        bool(
            mixed_classes["false_negative"].eq(10).all()
        ),

    "na_does_not_create_object_false_positives":
        bool(
            mixed_classes["false_positive"].eq(0).all()
        ),

    "mixed_na_macro_f1":
        np.isclose(mixed_metrics["macro_f1"], 2 / 3)
}

metric_unit_test_df = pd.DataFrame([
    {"test": name, "passed": bool(passed)}
    for name, passed in metric_unit_tests.items()
])

assert metric_unit_test_df["passed"].all()

print("\nMETRIC UNIT TESTS")

display(metric_unit_test_df)

# ------------------------------------------------------------
# 8. GLOBAL AND CATEGORY METRICS
# ------------------------------------------------------------

global_error_records = []
class_error_parts = []

for agent, matrix in error_confusion_matrices.items():

    global_metrics, class_metrics = (
        calculate_confusion_metrics(matrix)
    )

    global_error_records.append({
        "agent": agent,
        **global_metrics
    })

    class_metrics["agent"] = agent
    class_error_parts.append(class_metrics)

independent_global_metrics_df = pd.DataFrame(
    global_error_records
)

independent_class_metrics_df = pd.concat(
    class_error_parts,
    ignore_index=True
)

assert len(independent_global_metrics_df) == 6
assert len(independent_class_metrics_df) == 96

print("\nINDEPENDENT GLOBAL METRICS")

display(independent_global_metrics_df.round(6))

# ------------------------------------------------------------
# 9. PREVIOUS ACCURACY VALIDATION
# ------------------------------------------------------------

accuracy_validation_df = (
    independent_global_metrics_df[
        ["agent", "accuracy"]
    ]
    .merge(
        human_ai_global_df[
            ["agent", "accuracy"]
        ].rename(columns={
            "accuracy": "previous_accuracy"
        }),
        on="agent",
        validate="one_to_one"
    )
)

accuracy_validation_df["absolute_error"] = (
    accuracy_validation_df["accuracy"]
    - accuracy_validation_df["previous_accuracy"]
).abs()

accuracy_validation_df["passed"] = (
    accuracy_validation_df["absolute_error"] <= 1e-10
)

assert accuracy_validation_df["passed"].all()

print("\nPREVIOUS ACCURACY VALIDATION")

display(accuracy_validation_df)

# ------------------------------------------------------------
# 10. SCIKIT-LEARN METRIC CROSS-CHECK
# ------------------------------------------------------------

metric_validation_records = []

for agent, matrix in error_confusion_matrices.items():

    true_labels = []
    predicted_labels = []

    for i, true_category in enumerate(error_categories):

        for j, predicted_category in enumerate(
            error_response_categories
        ):

            count = int(matrix[i, j])

            true_labels.extend([true_category] * count)
            predicted_labels.extend([predicted_category] * count)

    reference_metrics = {
        "accuracy": accuracy_score(
            true_labels, predicted_labels
        ),

        "macro_precision": precision_score(
            true_labels,
            predicted_labels,
            labels=error_categories,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            true_labels,
            predicted_labels,
            labels=error_categories,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            true_labels,
            predicted_labels,
            labels=error_categories,
            average="macro",
            zero_division=0
        ),

        # Balanced accuracy equals mean recall across
        # the 16 true object categories.
        "balanced_accuracy": recall_score(
            true_labels,
            predicted_labels,
            labels=error_categories,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            true_labels,
            predicted_labels,
            labels=error_categories,
            average="weighted",
            zero_division=0
        )
    }

    independent_row = (
        independent_global_metrics_df.loc[
            independent_global_metrics_df["agent"].eq(agent)
        ].iloc[0]
    )

    for metric, reference_value in reference_metrics.items():

        independent_value = float(independent_row[metric])

        absolute_error = abs(
            independent_value - reference_value
        )

        metric_validation_records.append({
            "agent": agent,
            "metric": metric,
            "independent_value": independent_value,
            "sklearn_value": reference_value,
            "absolute_error": absolute_error,
            "passed": absolute_error <= 1e-10
        })

metric_validation_df = pd.DataFrame(
    metric_validation_records
)

assert len(metric_validation_df) == 36
assert metric_validation_df["passed"].all()

print("\nMETRIC CROSS-CHECK")

display(
    metric_validation_df.groupby("metric").agg(
        tests=("passed", "size"),
        passed=("passed", "sum"),
        maximum_error=("absolute_error", "max")
    )
)

# ------------------------------------------------------------
# 11. NORMALIZED CONFUSION MATRICES
# ------------------------------------------------------------

def normalize_confusion_rows(matrix):

    matrix = np.asarray(matrix, dtype=np.float64)

    row_totals = matrix.sum(axis=1, keepdims=True)

    return np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix),
        where=row_totals > 0
    )


normalized_error_matrices = {
    agent: normalize_confusion_rows(matrix)
    for agent, matrix in error_confusion_matrices.items()
}

confusion_long_records = []

for agent, matrix in error_confusion_matrices.items():

    normalized = normalized_error_matrices[agent]

    assert np.allclose(normalized.sum(axis=1), 1)

    for i, true_category in enumerate(error_categories):

        for j, predicted_category in enumerate(
            error_response_categories
        ):

            confusion_long_records.append({
                "agent": agent,
                "true_category": true_category,
                "predicted_category": predicted_category,
                "count": int(matrix[i, j]),
                "row_normalized_pct": normalized[i, j] * 100,
                "is_error": i != j,
                "is_na": predicted_category == "na"
            })

error_confusion_long_df = pd.DataFrame(
    confusion_long_records
)

assert len(error_confusion_long_df) == 6 * 16 * 17

# ------------------------------------------------------------
# 12. MOST COMMON OBJECT CONFUSIONS
# ------------------------------------------------------------

top_error_pairs_df = (
    error_confusion_long_df.loc[
        error_confusion_long_df["is_error"]
        & ~error_confusion_long_df["is_na"]
        & error_confusion_long_df["count"].gt(0)
    ]
    .sort_values(
        ["agent", "row_normalized_pct"],
        ascending=[True, False]
    )
    .groupby("agent", group_keys=False)
    .head(10)
    .reset_index(drop=True)
)

print("\nMOST COMMON HUMAN CLASSIFICATION ERRORS")

display(
    top_error_pairs_df.loc[
        top_error_pairs_df["agent"].eq("human")
    ].round(3)
)

print("\nMOST COMMON AI CLASSIFICATION ERRORS")

display(
    top_error_pairs_df.loc[
        ~top_error_pairs_df["agent"].eq("human")
    ].round(3)
)

# ------------------------------------------------------------
# 13. CATEGORY-LEVEL HUMAN-AI PERFORMANCE GAP
# ------------------------------------------------------------

category_recall_matrix = (
    independent_class_metrics_df.pivot(
        index="category",
        columns="agent",
        values="recall"
    )
    .reindex(
        index=error_categories,
        columns=error_agents
    )
    * 100
)

category_human_gap_matrix = (
    category_recall_matrix.drop(columns="human")
    .subtract(
        category_recall_matrix["human"],
        axis=0
    )
)

category_human_gap_df = (
    category_human_gap_matrix
    .reset_index()
    .melt(
        id_vars="category",
        var_name="model",
        value_name="human_difference_pp"
    )
)

print("\nCATEGORY RECALL (%)")

display(category_recall_matrix.round(2))

# ------------------------------------------------------------
# 14. HUMAN-AI ERROR PATTERN SIMILARITY
# ------------------------------------------------------------

# Compare object-to-object confusions only.
# NA responses are excluded from this similarity analysis,
# but retained in all classification accuracy calculations.

object_error_matrices = {}

for agent, matrix in error_confusion_matrices.items():

    errors = matrix[:, :16].astype(np.float64).copy()

    np.fill_diagonal(errors, 0)

    object_error_matrices[agent] = errors

conditional_error_matrices = {
    agent: normalize_confusion_rows(matrix)
    for agent, matrix in object_error_matrices.items()
}

similarity_records = []

for agent_a in error_agents:

    for agent_b in error_agents:

        valid_rows = (
            (object_error_matrices[agent_a].sum(axis=1) > 0)
            &
            (object_error_matrices[agent_b].sum(axis=1) > 0)
        )

        mask = (
            ~np.eye(16, dtype=bool)
            & valid_rows[:, None]
        )

        vector_a = conditional_error_matrices[agent_a][mask]
        vector_b = conditional_error_matrices[agent_b][mask]

        if (
            len(vector_a) >= 2
            and np.unique(vector_a).size > 1
            and np.unique(vector_b).size > 1
        ):

            rho = float(
                spearmanr(vector_a, vector_b).statistic
            )

            status = "Valid"

        else:

            rho = np.nan
            status = "Undefined"

        similarity_records.append({
            "agent_a": agent_a,
            "agent_b": agent_b,
            "shared_valid_categories": int(valid_rows.sum()),
            "error_pairs": len(vector_a),
            "spearman_rho": rho,
            "status": status
        })

error_similarity_df = pd.DataFrame(
    similarity_records
)

assert len(error_similarity_df) == 36

human_error_similarity_df = (
    error_similarity_df.loc[
        error_similarity_df["agent_a"].eq("human")
        & ~error_similarity_df["agent_b"].eq("human")
    ]
    .sort_values("spearman_rho", ascending=False)
)

print("\nHUMAN-AI ERROR PATTERN SIMILARITY")

display(human_error_similarity_df.round(4))

# ------------------------------------------------------------
# 15. IMAGE-LEVEL HUMAN-AI ERROR OVERLAP
# ------------------------------------------------------------

image_error_overlap_df = error_predictions_df.merge(
    error_benchmark_df[
        IP_KEYS + [
            "human_trials",
            "correct_responses",
            "response_count_na"
        ]
    ].rename(columns={
        "human_trials": "verified_human_trials",
        "correct_responses": "verified_human_correct",
        "response_count_na": "verified_na_responses"
    }),
    on=IP_KEYS,
    how="left",
    validate="many_to_one"
)

assert len(image_error_overlap_df) == 36800

assert image_error_overlap_df[
    "verified_human_correct"
].notna().all()

image_error_overlap_df["human_outcome"] = np.select(
    [
        image_error_overlap_df[
            "verified_human_correct"
        ].eq(0),

        image_error_overlap_df[
            "verified_human_correct"
        ].eq(
            image_error_overlap_df["verified_human_trials"]
        )
    ],
    [
        "No correct human responses",
        "All human responses correct"
    ],
    default="Mixed human responses"
)

image_error_overlap_summary_df = (
    image_error_overlap_df.groupby(
        ["model", "human_outcome"]
    )
    .agg(
        images=("source_id", "size"),
        model_correct=("correct", "sum"),
        model_accuracy=("correct", "mean"),
        na_responses=("verified_na_responses", "sum")
    )
    .reset_index()
)

image_error_overlap_summary_df["model_accuracy_pct"] = (
    image_error_overlap_summary_df["model_accuracy"] * 100
)

print("\nMODEL PERFORMANCE BY HUMAN OUTCOME")

display(image_error_overlap_summary_df.round(4))

# ------------------------------------------------------------
# 16. FIGURE SAVE FUNCTION
# ------------------------------------------------------------

def save_error_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "svg"]:

        fig.savefig(
            ERROR_FIGURE_DIR / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

    error_saved_figures.append(name)

    plt.show()
    plt.close(fig)

# ------------------------------------------------------------
# 17. CONFUSION MATRIX VISUALIZATION
# ------------------------------------------------------------

fig, axes = plt.subplots(
    2, 3,
    figsize=(24, 15)
)

for ax, agent in zip(axes.flat, error_agents):

    sns.heatmap(
        normalized_error_matrices[agent] * 100,
        xticklabels=error_categories + ["NA"],
        yticklabels=error_categories,
        cmap="Blues",
        vmin=0,
        vmax=100,
        square=True,
        annot=True,
        fmt=".1f",
        annot_kws={"size": 6},
        cbar=False,
        ax=ax
    )

    ax.set_title(MODEL_DISPLAY_NAMES[agent])
    ax.set_xlabel("Predicted category / NA")
    ax.set_ylabel("True category")
    ax.tick_params(axis="x", rotation=90)

fig.suptitle(
    "Human and AI Confusion Matrices (%)",
    fontsize=18
)

save_error_figure(
    fig,
    "001_human_ai_confusion_matrices"
)

# ------------------------------------------------------------
# 18. CATEGORY RECALL
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 9))

sns.heatmap(
    category_recall_matrix.rename(
        columns=MODEL_DISPLAY_NAMES
    ),
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    vmin=0,
    vmax=100,
    linewidths=0.5,
    cbar_kws={"label": "Recall (%)"},
    ax=ax
)

ax.set_title("Category Recognition Performance")
ax.set_xlabel("Decision maker")
ax.set_ylabel("True category")

save_error_figure(
    fig,
    "002_category_recall"
)

# ------------------------------------------------------------
# 19. CATEGORY PERFORMANCE GAP
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 9))

sns.heatmap(
    category_human_gap_matrix.rename(
        columns=MODEL_DISPLAY_NAMES
    ),
    annot=True,
    fmt="+.1f",
    cmap="RdBu",
    center=0,
    vmin=-100,
    vmax=100,
    linewidths=0.5,
    cbar_kws={"label": "AI minus human recall (pp)"},
    ax=ax
)

ax.set_title("Category-Level Human-AI Performance Gap")
ax.set_xlabel("Model")
ax.set_ylabel("Category")

save_error_figure(
    fig,
    "003_category_human_ai_gap"
)

# ------------------------------------------------------------
# 20. ERROR SIMILARITY
# ------------------------------------------------------------

error_similarity_matrix = (
    error_similarity_df.pivot(
        index="agent_a",
        columns="agent_b",
        values="spearman_rho"
    )
    .reindex(
        index=error_agents,
        columns=error_agents
    )
    .rename(
        index=MODEL_DISPLAY_NAMES,
        columns=MODEL_DISPLAY_NAMES
    )
)

fig, ax = plt.subplots(figsize=(10, 8))

sns.heatmap(
    error_similarity_matrix,
    annot=True,
    fmt=".3f",
    cmap="RdBu",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    cbar_kws={"label": "Spearman correlation"},
    ax=ax
)

ax.set_title(
    "Conditional Object Confusion Similarity"
)

save_error_figure(
    fig,
    "004_error_pattern_similarity"
)

# ------------------------------------------------------------
# 21. HUMAN OUTCOME AND MODEL PERFORMANCE
# ------------------------------------------------------------

overlap_plot_df = image_error_overlap_summary_df.copy()

overlap_plot_df["model_name"] = (
    overlap_plot_df["model"].map(MODEL_DISPLAY_NAMES)
)

fig, ax = plt.subplots(figsize=(13, 6))

sns.barplot(
    data=overlap_plot_df,
    x="model_name",
    y="model_accuracy_pct",
    hue="human_outcome",
    hue_order=[
        "No correct human responses",
        "Mixed human responses",
        "All human responses correct"
    ],
    palette="colorblind",
    errorbar=None,
    ax=ax
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f", fontsize=8)

ax.set_ylim(0, 110)

ax.set_title(
    "AI Performance Across Human Recognition Outcomes"
)

ax.set_xlabel("Model")
ax.set_ylabel("Model accuracy (%)")
ax.legend(title="Human outcome")

save_error_figure(
    fig,
    "005_human_outcome_model_accuracy"
)

# ------------------------------------------------------------
# 22. NA RESPONSE DISTRIBUTION
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 5))

sns.barplot(
    data=na_response_summary_df,
    x="dataset",
    y="na_rate_pct",
    color="#0072B2",
    errorbar=None,
    ax=ax
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f%%", fontsize=9)

ax.set_title("NA Response Rate by Distortion Type")
ax.set_xlabel("Distortion type")
ax.set_ylabel("NA responses (%)")
ax.tick_params(axis="x", rotation=20)

save_error_figure(
    fig,
    "006_na_response_distribution"
)

# ------------------------------------------------------------
# 23. SAVE RESULTS
# ------------------------------------------------------------

error_analysis_tables = {
    "001_metric_unit_tests":
        metric_unit_test_df,

    "002_independent_global_metrics":
        independent_global_metrics_df,

    "003_independent_class_metrics":
        independent_class_metrics_df,

    "004_accuracy_validation":
        accuracy_validation_df,

    "005_metric_cross_validation":
        metric_validation_df,

    "006_confusion_matrices":
        error_confusion_long_df,

    "007_top_error_pairs":
        top_error_pairs_df,

    "008_category_human_ai_gap":
        category_human_gap_df,

    "009_error_similarity":
        error_similarity_df,

    "010_human_outcome_model_performance":
        image_error_overlap_summary_df,

    "011_na_response_audit":
        na_response_summary_df
}

for name, table in error_analysis_tables.items():

    table.to_csv(
        ERROR_TABLE_DIR / f"{name}.csv",
        index=False
    )

# ------------------------------------------------------------
# 24. FINAL VALIDATION
# ------------------------------------------------------------

assert len(error_saved_figures) == 6

assert human_confusion.sum() == 29440
assert human_confusion[:, -1].sum() == 178

assert sum(
    matrix.sum()
    for agent, matrix in error_confusion_matrices.items()
    if agent != "human"
) == 36800

assert metric_unit_test_df["passed"].all()
assert accuracy_validation_df["passed"].all()
assert metric_validation_df["passed"].all()

print("\n" + "=" * 65)
print("INDEPENDENT METRIC AND ERROR ANALYSIS SUMMARY")
print("=" * 65)

print("Human trials:", 29440)
print("Human correct responses:", 17069)
print("NA responses retained:", 178)
print("Human responses discarded: 0")

print(
    "Human accuracy, all trials (%):",
    round(17069 / 29440 * 100, 4)
)

print(
    "Human accuracy, excluding NA (%):",
    round(17069 / (29440 - 178) * 100, 4)
)

print("AI predictions:", 36800)
print("Confusion matrices:", 6)
print("Confusion matrix shape: 16 x 17")

print(
    "Metric unit tests passed:",
    metric_unit_test_df["passed"].sum(),
    "/",
    len(metric_unit_test_df)
)

print(
    "Previous accuracy checks passed:",
    accuracy_validation_df["passed"].sum(),
    "/",
    len(accuracy_validation_df)
)

print(
    "Metric cross-checks passed:",
    metric_validation_df["passed"].sum(),
    "/",
    len(metric_validation_df)
)

print(
    "Maximum metric calculation error:",
    metric_validation_df["absolute_error"].max()
)

print("Category metric combinations:", 96)
print("Saved tables:", len(error_analysis_tables))
print("Saved figures:", len(error_saved_figures))

print("Additional GPU inference: 0")
print("Existing predictions modified: 0")
print("Existing features modified: 0")

print(
    "Elapsed seconds:",
    round(time.perf_counter() - metric_audit_start, 2)
)

print("\nINDEPENDENT METRIC VALIDATION COMPLETED")

# %% Original notebook cell 313
# ============================================================
# HUMAN RESPONSE COUNT DIAGNOSTICS
# ============================================================

import pandas as pd
import numpy as np

diagnostic_df = ai_benchmark_df.copy()

expected_response_columns = [
    f"response_count_{category}"
    for category in AI_CATEGORY_ORDER
]

all_response_columns = [
    column
    for column in diagnostic_df.columns
    if column.startswith("response_count_")
]

extra_response_columns = [
    column
    for column in all_response_columns
    if column not in expected_response_columns
]

print("EXPECTED RESPONSE COLUMNS")
print(expected_response_columns)

print("\nALL AVAILABLE RESPONSE COLUMNS")
print(all_response_columns)

print("\nEXTRA RESPONSE COLUMNS")
print(extra_response_columns)

# Compare expected and recorded response counts.

diagnostic_df["standard_response_total"] = (
    diagnostic_df[expected_response_columns].sum(axis=1)
)

diagnostic_df["all_response_total"] = (
    diagnostic_df[all_response_columns].sum(axis=1)
)

diagnostic_df["missing_standard_responses"] = (
    diagnostic_df["human_trials"]
    - diagnostic_df["standard_response_total"]
)

diagnostic_df["missing_all_responses"] = (
    diagnostic_df["human_trials"]
    - diagnostic_df["all_response_total"]
)

problem_df = diagnostic_df.loc[
    diagnostic_df["missing_standard_responses"].ne(0)
].copy()

print("\nRESPONSE COUNT SUMMARY")

print("Total images:", len(diagnostic_df))

print(
    "Expected human responses:",
    diagnostic_df["human_trials"].sum()
)

print(
    "Responses in 16 categories:",
    diagnostic_df["standard_response_total"].sum()
)

print(
    "Responses in all available columns:",
    diagnostic_df["all_response_total"].sum()
)

print("Affected images:", len(problem_df))

print(
    "Missing standard responses:",
    diagnostic_df["missing_standard_responses"].sum()
)

print(
    "Missing responses after including all columns:",
    diagnostic_df["missing_all_responses"].sum()
)

print("\nEXTRA RESPONSE COUNTS")

if extra_response_columns:

    display(
        diagnostic_df[extra_response_columns]
        .sum()
        .sort_values(ascending=False)
        .to_frame("total_responses")
    )

else:

    print("No extra response columns found.")

print("\nMISMATCH DISTRIBUTION BY DATASET")

display(
    problem_df.groupby("dataset").agg(
        affected_images=("source_id", "size"),
        missing_responses=(
            "missing_standard_responses", "sum"
        )
    )
)

print("\nEXAMPLE AFFECTED IMAGES")

display(
    problem_df[
        IP_KEYS + [
            "human_trials",
            "correct_responses",
            "standard_response_total",
            "all_response_total",
            "missing_standard_responses"
        ] + extra_response_columns
    ].head(20)
)

# Independently verify correct human responses.

category_index = {
    category: i
    for i, category in enumerate(AI_CATEGORY_ORDER)
}

response_matrix = diagnostic_df[
    expected_response_columns
].to_numpy()

true_category_indices = (
    diagnostic_df["category"]
    .map(category_index)
    .to_numpy(dtype=int)
)

reconstructed_correct = response_matrix[
    np.arange(len(diagnostic_df)),
    true_category_indices
]

correct_mismatch_count = int(
    (
        reconstructed_correct
        != diagnostic_df["correct_responses"].to_numpy()
    ).sum()
)

print("\nCORRECT RESPONSE VALIDATION")

print(
    "Recorded correct responses:",
    diagnostic_df["correct_responses"].sum()
)

print(
    "Reconstructed correct responses:",
    reconstructed_correct.sum()
)

print(
    "Correct response mismatches:",
    correct_mismatch_count
)

print("\nDIAGNOSTICS COMPLETED")
