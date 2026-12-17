# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 310
# ============================================================
# CATEGORY MAPPING SENSITIVITY ANALYSIS
# ============================================================

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix
)

from scipy.stats import spearmanr

mapping_audit_start = time.perf_counter()

# ------------------------------------------------------------
# 1. ENVIRONMENT
# ------------------------------------------------------------

MAPPING_AUDIT_DIR = AUDIT_DIR / "category_mapping"

MAPPING_AUDIT_TABLE_DIR = MAPPING_AUDIT_DIR / "tables"
MAPPING_AUDIT_FIGURE_DIR = MAPPING_AUDIT_DIR / "figures"

for directory in [
    MAPPING_AUDIT_TABLE_DIR,
    MAPPING_AUDIT_FIGURE_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

MAPPING_METHODS = ["mean", "sum", "max"]

MAPPING_METHOD_LABELS = {
    "mean": "Mean",
    "sum": "Sum",
    "max": "Max"
}

assert len(AI_CATEGORY_ORDER) == 16
assert len(AI_MODEL_CONFIGS) == 5

category_array = np.asarray(AI_CATEGORY_ORDER)

category_size_df = pd.DataFrame({

    "category": AI_CATEGORY_ORDER,

    "imagenet_subclasses": [
        len(AI_CATEGORY_MAPPING[category])
        for category in AI_CATEGORY_ORDER
    ]
})

print("CATEGORY MAPPING STRUCTURE")

display(
    category_size_df.sort_values(
        "imagenet_subclasses",
        ascending=False
    )
)

# ------------------------------------------------------------
# 2. INDEPENDENT AGGREGATION FUNCTION
# ------------------------------------------------------------

def calculate_mapping_scores(probabilities, method):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    assert probabilities.ndim == 2
    assert probabilities.shape[1] == 1000
    assert np.isfinite(probabilities).all()

    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6,
        rtol=0
    )

    assert method in MAPPING_METHODS

    scores = []

    for category in AI_CATEGORY_ORDER:

        indices = AI_CATEGORY_MAPPING[category]

        selected = probabilities[:, indices]

        if method == "mean":

            category_score = selected.mean(axis=1)

        elif method == "sum":

            category_score = selected.sum(axis=1)

        else:

            category_score = selected.max(axis=1)

        scores.append(category_score)

    scores = np.column_stack(scores)

    assert scores.shape == (
        len(probabilities),
        16
    )

    assert np.isfinite(scores).all()

    return scores


def mapping_scores_to_predictions(scores):

    ranking = np.flip(
        np.argsort(scores, axis=1),
        axis=1
    )

    return category_array[ranking[:, 0]]


# ------------------------------------------------------------
# 3. SYNTHETIC MATHEMATICAL VALIDATION
# ------------------------------------------------------------

mapping_rng = np.random.default_rng(42)

synthetic_probabilities = mapping_rng.dirichlet(
    np.ones(1000),
    size=128
)

synthetic_mean = calculate_mapping_scores(
    synthetic_probabilities,
    "mean"
)

synthetic_sum = calculate_mapping_scores(
    synthetic_probabilities,
    "sum"
)

synthetic_max = calculate_mapping_scores(
    synthetic_probabilities,
    "max"
)

category_sizes = np.asarray([

    len(AI_CATEGORY_MAPPING[category])

    for category in AI_CATEGORY_ORDER
])

mapping_unit_tests = {

    "mean_sum_relationship": np.allclose(
        synthetic_sum,
        synthetic_mean * category_sizes,
        atol=1e-12,
        rtol=0
    ),

    "max_greater_equal_mean": bool(
        np.all(
            synthetic_max >= synthetic_mean - 1e-12
        )
    ),

    "sum_greater_equal_max": bool(
        np.all(
            synthetic_sum >= synthetic_max - 1e-12
        )
    ),

    "original_mean_equivalence": np.allclose(
        synthetic_mean,
        synthetic_probabilities @ AI_MAPPING_MATRIX,
        atol=1e-12,
        rtol=0
    ),

    "mapped_probability_mass": bool(
        np.all(
            synthetic_sum.sum(axis=1) <= 1 + 1e-12
        )
    )
}

# Categories with one ImageNet subclass must produce
# identical Mean, Sum and Max scores.

single_class_mask = category_sizes == 1

mapping_unit_tests["single_subclass_equivalence"] = bool(

    np.allclose(
        synthetic_mean[:, single_class_mask],
        synthetic_sum[:, single_class_mask],
        atol=1e-12,
        rtol=0
    )

    and

    np.allclose(
        synthetic_mean[:, single_class_mask],
        synthetic_max[:, single_class_mask],
        atol=1e-12,
        rtol=0
    )
)

mapping_unit_test_df = pd.DataFrame([

    {
        "test": name,
        "passed": bool(passed)
    }

    for name, passed in mapping_unit_tests.items()
])

display(mapping_unit_test_df)

assert all(mapping_unit_tests.values())

# ------------------------------------------------------------
# 4. LOAD SAVED MODEL PROBABILITIES
# ------------------------------------------------------------

mapping_prediction_parts = []
mapping_validation_records = []

for model_name in AI_MODEL_CONFIGS:

    print("\nProcessing:", model_name)

    model_dir = AI_PREDICTION_DIR / model_name

    model_predictions = pd.read_parquet(
        model_dir / "predictions.parquet"
    )

    row_order = pd.read_csv(

        model_dir / "output_row_order.csv",

        dtype={
            column: str
            for column in IP_KEYS + ["split"]
        },

        keep_default_na=False
    )

    with np.load(
        model_dir / "model_outputs.npz",
        allow_pickle=False
    ) as arrays:

        probabilities = arrays["probabilities"].copy()

        saved_category_scores = (
            arrays["category_scores"].copy()
        )

    assert len(model_predictions) == 7360
    assert len(row_order) == 7360

    assert probabilities.shape == (7360, 1000)
    assert saved_category_scores.shape == (7360, 16)

    assert not model_predictions.duplicated(
        IP_KEYS
    ).any()

    # Confirm that probability rows correspond to
    # the correct image identities.

    order_columns = IP_KEYS + ["split"]

    pd.testing.assert_frame_equal(

        model_predictions[order_columns]
        .astype(str)
        .reset_index(drop=True),

        row_order[order_columns]
        .astype(str)
        .reset_index(drop=True),

        check_dtype=False
    )

    # --------------------------------------------------------
    # 5. VERIFY ORIGINAL MEAN RESULTS
    # --------------------------------------------------------

    recalculated_mean = calculate_mapping_scores(
        probabilities,
        "mean"
    )

    recalculated_predictions = (
        mapping_scores_to_predictions(
            recalculated_mean
        )
    )

    stored_labels = (
        model_predictions["predicted_category"]
        .to_numpy()
    )

    score_error = float(

        np.max(
            np.abs(
                recalculated_mean
                - saved_category_scores
            )
        )
    )

    table_scores = model_predictions[
        [f"score_{c}" for c in AI_CATEGORY_ORDER]
    ].to_numpy(dtype=np.float64)

    table_score_error = float(

        np.max(
            np.abs(
                recalculated_mean - table_scores
            )
        )
    )

    reproduced_count = int(

        (
            recalculated_predictions == stored_labels
        ).sum()
    )

    mapping_validation_records.append({

        "model": model_name,

        "images": len(model_predictions),

        "reproduced_mean_predictions":
            reproduced_count,

        "maximum_array_score_error":
            score_error,

        "maximum_table_score_error":
            table_score_error,

        "row_alignment_passed": True
    })

    assert score_error <= 1e-6
    assert table_score_error <= 1e-6

    assert reproduced_count == len(
        model_predictions
    ), f"Mean reproduction failed: {model_name}"

    # --------------------------------------------------------
    # 6. COMPARE ALL THREE MAPPING METHODS
    # --------------------------------------------------------

    for method in MAPPING_METHODS:

        scores = calculate_mapping_scores(
            probabilities,
            method
        )

        predictions = mapping_scores_to_predictions(
            scores
        )

        result = model_predictions[

            IP_KEYS + [
                "split",
                "human_accuracy"
            ]

        ].copy()

        result["model"] = model_name
        result["mapping_method"] = method

        result["predicted_category"] = predictions

        result["correct"] = (

            result["predicted_category"]
            == result["category"]

        ).astype(int)

        result["changed_from_mean"] = (
            predictions != recalculated_predictions
        )

        result["predicted_category_subclasses"] = (

            result["predicted_category"]

            .map(
                category_size_df.set_index(
                    "category"
                )["imagenet_subclasses"]
            )
        )

        mapping_prediction_parts.append(result)

    del probabilities
    del saved_category_scores

mapping_sensitivity_df = pd.concat(
    mapping_prediction_parts,
    ignore_index=True
)

mapping_validation_df = pd.DataFrame(
    mapping_validation_records
)

assert len(mapping_sensitivity_df) == (
    7360 * 5 * 3
)

assert not mapping_sensitivity_df.duplicated(

    IP_KEYS + [
        "model",
        "mapping_method"
    ]

).any()

assert not mapping_sensitivity_df.loc[

    mapping_sensitivity_df[
        "mapping_method"
    ].eq("mean"),

    "changed_from_mean"

].any()

print("\nORIGINAL MEAN REPRODUCTION")

display(mapping_validation_df)

# ------------------------------------------------------------
# 7. GLOBAL CLASSIFICATION METRICS
# ------------------------------------------------------------

mapping_metric_records = []

for (model_name, method), group in (

    mapping_sensitivity_df.groupby(
        ["model", "mapping_method"]
    )
):

    y_true = group["category"]
    y_pred = group["predicted_category"]

    mapping_metric_records.append({

        "model": model_name,

        "mapping_method": method,

        "images": len(group),

        "accuracy_pct": accuracy_score(
            y_true, y_pred
        ) * 100,

        "balanced_accuracy_pct":
            balanced_accuracy_score(
                y_true, y_pred
            ) * 100,

        "macro_precision_pct": precision_score(
            y_true,
            y_pred,
            labels=AI_CATEGORY_ORDER,
            average="macro",
            zero_division=0
        ) * 100,

        "macro_recall_pct": recall_score(
            y_true,
            y_pred,
            labels=AI_CATEGORY_ORDER,
            average="macro",
            zero_division=0
        ) * 100,

        "macro_f1_pct": f1_score(
            y_true,
            y_pred,
            labels=AI_CATEGORY_ORDER,
            average="macro",
            zero_division=0
        ) * 100,

        "changed_from_mean_pct":
            group["changed_from_mean"].mean() * 100,

        "mean_predicted_subclass_count":
            group["predicted_category_subclasses"].mean()
    })

mapping_global_metrics_df = pd.DataFrame(
    mapping_metric_records
)

mean_reference_df = mapping_global_metrics_df.loc[

    mapping_global_metrics_df[
        "mapping_method"
    ].eq("mean"),

    ["model", "accuracy_pct"]

].rename(columns={
    "accuracy_pct": "mean_reference_accuracy_pct"
})

mapping_global_metrics_df = (
    mapping_global_metrics_df.merge(
        mean_reference_df,
        on="model",
        validate="many_to_one"
    )
)

mapping_global_metrics_df["difference_from_mean_pp"] = (

    mapping_global_metrics_df["accuracy_pct"]

    - mapping_global_metrics_df[
        "mean_reference_accuracy_pct"
    ]
)

print("\nGLOBAL MAPPING PERFORMANCE")

display(
    mapping_global_metrics_df.round(4)
)

# ------------------------------------------------------------
# 8. DATASET, CONDITION AND SPLIT ANALYSIS
# ------------------------------------------------------------

def summarize_mapping_performance(frame, group_columns):

    result = (

        frame.groupby(group_columns)

        .agg(

            images=("source_id", "size"),

            correct_predictions=("correct", "sum"),

            accuracy=("correct", "mean"),

            changed_from_mean_rate=(
                "changed_from_mean",
                "mean"
            )
        )

        .reset_index()
    )

    result["accuracy_pct"] = result["accuracy"] * 100

    result["changed_from_mean_pct"] = (
        result["changed_from_mean_rate"] * 100
    )

    return result


mapping_dataset_df = summarize_mapping_performance(

    mapping_sensitivity_df,

    ["model", "mapping_method", "dataset"]
)

mapping_condition_df = summarize_mapping_performance(

    mapping_sensitivity_df,

    [
        "model",
        "mapping_method",
        "dataset",
        "condition_normalized"
    ]
)

mapping_split_df = summarize_mapping_performance(

    mapping_sensitivity_df,

    ["model", "mapping_method", "split"]
)

mapping_category_df = summarize_mapping_performance(

    mapping_sensitivity_df,

    ["model", "mapping_method", "category"]
)

mapping_category_df = mapping_category_df.merge(

    category_size_df,

    on="category",

    validate="many_to_one"
)

assert len(mapping_dataset_df) == 90
assert len(mapping_condition_df) == 615
assert len(mapping_split_df) == 45
assert len(mapping_category_df) == 240

# ------------------------------------------------------------
# 9. CATEGORY PREDICTION DISTRIBUTION
# ------------------------------------------------------------

category_distribution_records = []

for (model_name, method), group in (

    mapping_sensitivity_df.groupby(
        ["model", "mapping_method"]
    )
):

    true_counts = (

        group["category"]
        .value_counts()
        .reindex(AI_CATEGORY_ORDER, fill_value=0)
    )

    predicted_counts = (

        group["predicted_category"]
        .value_counts()
        .reindex(AI_CATEGORY_ORDER, fill_value=0)
    )

    for category in AI_CATEGORY_ORDER:

        category_distribution_records.append({

            "model": model_name,

            "mapping_method": method,

            "category": category,

            "imagenet_subclasses":
                len(AI_CATEGORY_MAPPING[category]),

            "true_count":
                int(true_counts[category]),

            "predicted_count":
                int(predicted_counts[category]),

            "true_share_pct":
                true_counts[category] / len(group) * 100,

            "predicted_share_pct":
                predicted_counts[category] / len(group) * 100,

            "prediction_ratio":

                predicted_counts[category]
                / true_counts[category]

                if true_counts[category] > 0
                else np.nan
        })

mapping_distribution_df = pd.DataFrame(
    category_distribution_records
)

mapping_distribution_df["prediction_share_error_pp"] = (

    mapping_distribution_df["predicted_share_pct"]

    - mapping_distribution_df["true_share_pct"]
)

# ------------------------------------------------------------
# 10. SUBCLASS COUNT ASSOCIATION
# ------------------------------------------------------------

subclass_association_records = []

for (model_name, method), group in (

    mapping_distribution_df.groupby(
        ["model", "mapping_method"]
    )
):

    x = group["imagenet_subclasses"].to_numpy()

    y = group["prediction_share_error_pp"].to_numpy()

    if np.unique(x).size > 1 and np.unique(y).size > 1:

        rho = float(
            spearmanr(x, y).statistic
        )

        status = "Valid"

    else:

        rho = np.nan
        status = "Constant input"

    subclass_association_records.append({

        "model": model_name,

        "mapping_method": method,

        "categories": len(group),

        "spearman_rho": rho,

        "status": status
    })

subclass_association_df = pd.DataFrame(
    subclass_association_records
)

print("\nSUBCLASS COUNT AND PREDICTION DISTRIBUTION")

display(subclass_association_df.round(4))

# ------------------------------------------------------------
# 11. MODEL RANKING STABILITY
# ------------------------------------------------------------

mapping_ranking_df = mapping_global_metrics_df[

    ["model", "mapping_method", "accuracy_pct"]

].copy()

mapping_ranking_df["rank"] = (

    mapping_ranking_df.groupby("mapping_method")[
        "accuracy_pct"
    ]

    .rank(
        ascending=False,
        method="min"
    )

    .astype(int)
)

mapping_ranking_matrix = (

    mapping_ranking_df.pivot(

        index="model",

        columns="mapping_method",

        values="rank"
    )

    .reindex(columns=MAPPING_METHODS)
)

print("\nMODEL RANKING BY MAPPING METHOD")

display(mapping_ranking_matrix)

# ------------------------------------------------------------
# 12. LOWEST CONTRAST SENSITIVITY
# ------------------------------------------------------------

mapping_lowest_contrast_df = mapping_condition_df.loc[

    mapping_condition_df["dataset"].eq("contrast")

    & mapping_condition_df[
        "condition_normalized"
    ].eq("c01")

].copy()

print("\nLOWEST CONTRAST ACCURACY (%)")

display(

    mapping_lowest_contrast_df.pivot(

        index="model",

        columns="mapping_method",

        values="accuracy_pct"

    ).reindex(
        columns=MAPPING_METHODS
    ).round(3)
)

# ------------------------------------------------------------
# 13. CONFUSION MATRICES
# ------------------------------------------------------------

mapping_confusion_records = []

for (model_name, method), group in (

    mapping_sensitivity_df.groupby(
        ["model", "mapping_method"]
    )
):

    matrix = confusion_matrix(

        group["category"],

        group["predicted_category"],

        labels=AI_CATEGORY_ORDER
    )

    assert matrix.sum() == len(group)

    assert np.trace(matrix) == group["correct"].sum()

    for i, true_category in enumerate(
        AI_CATEGORY_ORDER
    ):

        for j, predicted_category in enumerate(
            AI_CATEGORY_ORDER
        ):

            mapping_confusion_records.append({

                "model": model_name,

                "mapping_method": method,

                "true_category": true_category,

                "predicted_category":
                    predicted_category,

                "count": int(matrix[i, j])
            })

mapping_confusion_df = pd.DataFrame(
    mapping_confusion_records
)

assert len(mapping_confusion_df) == (
    5 * 3 * 16 * 16
)

# ------------------------------------------------------------
# 14. FIGURE SAVE FUNCTION
# ------------------------------------------------------------

mapping_saved_figures = []

def save_mapping_audit_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "svg"]:

        fig.savefig(

            MAPPING_AUDIT_FIGURE_DIR
            / f"{name}.{extension}",

            dpi=300,

            bbox_inches="tight",

            facecolor="white"
        )

    mapping_saved_figures.append(name)

    plt.show()
    plt.close(fig)


# ------------------------------------------------------------
# 15. GLOBAL ACCURACY COMPARISON
# ------------------------------------------------------------

mapping_plot_df = mapping_global_metrics_df.copy()

mapping_plot_df["model_name"] = (

    mapping_plot_df["model"]
    .map(MODEL_DISPLAY_NAMES)
)

fig, ax = plt.subplots(figsize=(12, 6))

sns.barplot(

    data=mapping_plot_df,

    x="model_name",

    y="accuracy_pct",

    hue="mapping_method",

    hue_order=MAPPING_METHODS,

    palette="colorblind",

    errorbar=None,

    ax=ax
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.1f",
        fontsize=8
    )

ax.axhline(

    AI_CHANCE_LEVEL * 100,

    linestyle="--",

    color="gray",

    label="Chance level"
)

ax.set_ylim(0, 105)

ax.set_title(
    "Classification Accuracy by Category Mapping Method"
)

ax.set_xlabel("Model")
ax.set_ylabel("Accuracy (%)")
ax.legend(title="Mapping method")

save_mapping_audit_figure(
    fig,
    "001_global_mapping_accuracy"
)

# ------------------------------------------------------------
# 16. CATEGORY DISTRIBUTION HEATMAPS
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 3,
    figsize=(19, 8),
    sharey=True
)

distribution_limit = max(

    1.0,

    float(

        mapping_distribution_df[
            "prediction_share_error_pp"
        ].abs().max()
    )
)

category_display_order = (

    category_size_df.sort_values(
        ["imagenet_subclasses", "category"],
        ascending=[False, True]
    )["category"].tolist()
)

for ax, method in zip(axes, MAPPING_METHODS):

    matrix = (

        mapping_distribution_df.loc[

            mapping_distribution_df[
                "mapping_method"
            ].eq(method)

        ]

        .pivot(

            index="category",

            columns="model",

            values="prediction_share_error_pp"
        )

        .reindex(
            index=category_display_order,
            columns=COMPARISON_ORDER[1:]
        )

        .rename(columns=MODEL_DISPLAY_NAMES)
    )

    sns.heatmap(

        matrix,

        annot=True,

        fmt="+.1f",

        cmap="RdBu_r",

        center=0,

        vmin=-distribution_limit,

        vmax=distribution_limit,

        cbar_kws={"label": "Prediction share error (pp)"},

        ax=ax
    )

    ax.set_title(method.upper())

    ax.set_xlabel("Model")

    ax.set_ylabel(
        "Category" if method == "mean" else ""
    )

fig.suptitle(
    "Category Prediction Distribution Bias",
    fontsize=15
)

save_mapping_audit_figure(
    fig,
    "002_category_distribution_bias"
)

# ------------------------------------------------------------
# 17. SUBCLASS COUNT ASSOCIATION HEATMAP
# ------------------------------------------------------------

association_matrix = (

    subclass_association_df.pivot(

        index="model",

        columns="mapping_method",

        values="spearman_rho"
    )

    .reindex(

        index=COMPARISON_ORDER[1:],

        columns=MAPPING_METHODS
    )

    .rename(index=MODEL_DISPLAY_NAMES)
)

fig, ax = plt.subplots(figsize=(8, 6))

sns.heatmap(

    association_matrix,

    annot=True,

    fmt=".3f",

    cmap="RdBu_r",

    center=0,

    vmin=-1,

    vmax=1,

    cbar_kws={"label": "Spearman correlation"},

    ax=ax
)

ax.set_title(
    "Subclass Count and Prediction Share Association"
)

ax.set_xlabel("Mapping method")
ax.set_ylabel("Model")

save_mapping_audit_figure(
    fig,
    "003_subclass_count_association"
)

# ------------------------------------------------------------
# 18. CATEGORY ACCURACY DIFFERENCES
# ------------------------------------------------------------

category_mean_reference = mapping_category_df.loc[

    mapping_category_df[
        "mapping_method"
    ].eq("mean"),

    ["model", "category", "accuracy_pct"]

].rename(columns={
    "accuracy_pct": "mean_accuracy_pct"
})

mapping_category_difference_df = (

    mapping_category_df.merge(

        category_mean_reference,

        on=["model", "category"],

        validate="many_to_one"
    )
)

mapping_category_difference_df["difference_pp"] = (

    mapping_category_difference_df["accuracy_pct"]

    - mapping_category_difference_df[
        "mean_accuracy_pct"
    ]
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 8),
    sharey=True
)

for ax, method in zip(axes, ["sum", "max"]):

    matrix = (

        mapping_category_difference_df.loc[

            mapping_category_difference_df[
                "mapping_method"
            ].eq(method)

        ]

        .pivot(

            index="category",

            columns="model",

            values="difference_pp"
        )

        .reindex(
            index=category_display_order,
            columns=COMPARISON_ORDER[1:]
        )

        .rename(columns=MODEL_DISPLAY_NAMES)
    )

    sns.heatmap(

        matrix,

        annot=True,

        fmt="+.1f",

        cmap="RdBu",

        center=0,

        vmin=-100,

        vmax=100,

        cbar_kws={"label": "Accuracy difference (pp)"},

        ax=ax
    )

    ax.set_title(f"{method.upper()} minus MEAN")
    ax.set_xlabel("Model")

fig.suptitle(
    "Category-Level Mapping Sensitivity",
    fontsize=15
)

save_mapping_audit_figure(
    fig,
    "004_category_accuracy_sensitivity"
)

# ------------------------------------------------------------
# 19. SAVE ALL RESULTS
# ------------------------------------------------------------

mapping_audit_tables = {

    "001_category_sizes":
        category_size_df,

    "002_unit_tests":
        mapping_unit_test_df,

    "003_mean_reproduction":
        mapping_validation_df,

    "004_global_metrics":
        mapping_global_metrics_df,

    "005_dataset_performance":
        mapping_dataset_df,

    "006_condition_performance":
        mapping_condition_df,

    "007_split_performance":
        mapping_split_df,

    "008_category_performance":
        mapping_category_df,

    "009_category_distribution":
        mapping_distribution_df,

    "010_subclass_association":
        subclass_association_df,

    "011_model_ranking":
        mapping_ranking_df,

    "012_lowest_contrast":
        mapping_lowest_contrast_df,

    "013_confusion_matrices":
        mapping_confusion_df,

    "014_category_accuracy_difference":
        mapping_category_difference_df
}

for name, table in mapping_audit_tables.items():

    table.to_csv(

        MAPPING_AUDIT_TABLE_DIR / f"{name}.csv",

        index=False
    )

mapping_sensitivity_df.to_parquet(

    MAPPING_AUDIT_TABLE_DIR
    / "mapping_sensitivity_predictions.parquet",

    index=False
)

# ------------------------------------------------------------
# 20. FINAL VALIDATION
# ------------------------------------------------------------

assert mapping_validation_df[
    "reproduced_mean_predictions"
].sum() == 36800

assert len(mapping_global_metrics_df) == 15

assert len(mapping_saved_figures) == 4

print("\n" + "=" * 65)

print("CATEGORY MAPPING SENSITIVITY SUMMARY")

print("=" * 65)

print("Models:", len(AI_MODEL_CONFIGS))

print("Mapping methods:", len(MAPPING_METHODS))

print("Human categories:", len(AI_CATEGORY_ORDER))

print("Images per model:", 7360)

print("Saved ImageNet probabilities evaluated:", 36800000)

print("Total mapping decisions:", len(mapping_sensitivity_df))

print(
    "Original Mean predictions reproduced:",
    mapping_validation_df[
        "reproduced_mean_predictions"
    ].sum()
)

print(
    "Mathematical unit tests passed:",
    mapping_unit_test_df["passed"].sum(),
    "/",
    len(mapping_unit_test_df)
)

print("Global metric combinations:", len(mapping_global_metrics_df))

print("Category performance combinations:", len(mapping_category_df))

print("Confusion matrices:", 15)

print("Saved tables:", len(mapping_audit_tables))

print("Saved figures:", len(mapping_saved_figures))

print("Additional GPU inference: 0")

print("Original predictions modified: 0")

print("Primary mapping method: MEAN")

print(

    "Elapsed seconds:",

    round(
        time.perf_counter() - mapping_audit_start,
        2
    )
)

print("\nCATEGORY MAPPING SENSITIVITY ANALYSIS COMPLETED")
