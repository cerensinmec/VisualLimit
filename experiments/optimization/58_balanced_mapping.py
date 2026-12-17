# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 315
# ============================================================
# SYSTEMATIC CATEGORY BIAS AND BALANCED MAPPING OPTIMIZATION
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
    f1_score
)

bias_start = time.perf_counter()

BIAS_DIR = AUDIT_DIR / "systematic_category_bias"
BIAS_TABLE_DIR = BIAS_DIR / "tables"
BIAS_FIGURE_DIR = BIAS_DIR / "figures"

for directory in [BIAS_TABLE_DIR, BIAS_FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

BIAS_CATEGORIES = list(AI_CATEGORY_ORDER)
BIAS_MODELS = list(AI_MODEL_CONFIGS)

ALPHA_GRID = np.round(
    np.linspace(0, 1, 21),
    2
)

assert len(BIAS_CATEGORIES) == 16
assert len(BIAS_MODELS) == 5

subclass_counts = np.array([
    len(AI_CATEGORY_MAPPING[category])
    for category in BIAS_CATEGORIES
], dtype=np.float64)

clock_index = BIAS_CATEGORIES.index("clock")
knife_index = BIAS_CATEGORIES.index("knife")

assert (subclass_counts > 0).all()

bias_diagnostic_parts = []
bias_condition_parts = []
bias_category_parts = []
optimization_records = []
selected_mapping_records = []
validation_comparison_parts = []

# ------------------------------------------------------------
# 1. BALANCED CATEGORY MAPPING
# ------------------------------------------------------------

def calculate_category_sums(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    assert probabilities.ndim == 2
    assert probabilities.shape[1] == 1000
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1,
        atol=1e-6
    )

    return np.column_stack([
        probabilities[
            :, AI_CATEGORY_MAPPING[category]
        ].sum(axis=1)
        for category in BIAS_CATEGORIES
    ])


def balanced_mapping_scores(category_sums, alpha):

    assert 0 <= alpha <= 1

    return (
        category_sums
        / np.power(subclass_counts, alpha)
    )


def balanced_mapping_predictions(category_sums, alpha):

    scores = balanced_mapping_scores(
        category_sums,
        alpha
    )

    # Preserve the original ranking convention.
    indices = np.flip(
        np.argsort(scores, axis=1),
        axis=1
    )[:, 0]

    return np.asarray(BIAS_CATEGORIES)[indices]


# ------------------------------------------------------------
# 2. EVALUATION METRICS
# ------------------------------------------------------------

def calculate_bias_metrics(true_labels, predictions):

    true_labels = np.asarray(true_labels)
    predictions = np.asarray(predictions)

    clock_negative = true_labels != "clock"
    knife_negative = true_labels != "knife"

    false_clock = (
        clock_negative
        & (predictions == "clock")
    )

    false_knife = (
        knife_negative
        & (predictions == "knife")
    )

    return {
        "accuracy": accuracy_score(
            true_labels, predictions
        ),

        "macro_f1": f1_score(
            true_labels,
            predictions,
            labels=BIAS_CATEGORIES,
            average="macro",
            zero_division=0
        ),

        "clock_precision": precision_score(
            true_labels == "clock",
            predictions == "clock",
            zero_division=0
        ),

        "clock_recall": recall_score(
            true_labels == "clock",
            predictions == "clock",
            zero_division=0
        ),

        "clock_false_predictions":
            int(false_clock.sum()),

        "clock_false_positive_rate":
            float(
                false_clock.sum()
                / clock_negative.sum()
            ),

        "knife_precision": precision_score(
            true_labels == "knife",
            predictions == "knife",
            zero_division=0
        ),

        "knife_recall": recall_score(
            true_labels == "knife",
            predictions == "knife",
            zero_division=0
        ),

        "knife_false_predictions":
            int(false_knife.sum()),

        "knife_false_positive_rate":
            float(
                false_knife.sum()
                / knife_negative.sum()
            )
    }


# ------------------------------------------------------------
# 3. IMAGENET INDEX LOOKUP
# ------------------------------------------------------------

imagenet_to_human = {}

for category, indices in AI_CATEGORY_MAPPING.items():

    for index in indices:

        assert int(index) not in imagenet_to_human

        imagenet_to_human[int(index)] = category

assert len(imagenet_to_human) == 207

# ------------------------------------------------------------
# 4. LOAD EACH MODEL'S EXISTING OUTPUTS
# ------------------------------------------------------------

for model_name in BIAS_MODELS:

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    model_dir = AI_PREDICTION_DIR / model_name

    predictions_df = pd.read_parquet(
        model_dir / "predictions.parquet"
    )

    row_order_df = pd.read_csv(
        model_dir / "output_row_order.csv",
        dtype={
            column: str
            for column in IP_KEYS + ["split"]
        },
        keep_default_na=False
    )

    with np.load(
        model_dir / "model_outputs.npz"
    ) as outputs:

        probabilities = outputs[
            "probabilities"
        ].astype(np.float64)

        original_scores = outputs[
            "category_scores"
        ].astype(np.float64)

    assert len(predictions_df) == 7360

    pd.testing.assert_frame_equal(
        predictions_df[
            IP_KEYS + ["split"]
        ].astype(str).reset_index(drop=True),

        row_order_df[
            IP_KEYS + ["split"]
        ].astype(str).reset_index(drop=True)
    )

    assert probabilities.shape == (7360, 1000)
    assert original_scores.shape == (7360, 16)

    category_sums = calculate_category_sums(
        probabilities
    )

    mean_scores = balanced_mapping_scores(
        category_sums, 1
    )

    np.testing.assert_allclose(
        mean_scores,
        original_scores,
        atol=1e-6,
        rtol=1e-6
    )

    mean_predictions = balanced_mapping_predictions(
        category_sums, 1
    )

    np.testing.assert_array_equal(
        mean_predictions,
        predictions_df["predicted_category"].to_numpy()
    )

    true_labels = predictions_df[
        "category"
    ].to_numpy()

    train_mask = predictions_df[
        "split"
    ].eq("train").to_numpy()

    val_mask = predictions_df[
        "split"
    ].eq("validation").to_numpy()

    test_mask = predictions_df[
        "split"
    ].eq("test").to_numpy()

    # Support the existing short validation label.
    if val_mask.sum() == 0:

        val_mask = predictions_df[
            "split"
        ].eq("val").to_numpy()

    assert train_mask.sum() == 5160
    assert val_mask.sum() == 1104
    assert test_mask.sum() == 1096

    assert not (train_mask & val_mask).any()
    assert not (train_mask & test_mask).any()
    assert not (val_mask & test_mask).any()

    # Diagnostics and optimization use development data only.
    development_mask = train_mask | val_mask

    # --------------------------------------------------------
    # 5. DIAGNOSE RAW IMAGENET PREDICTIONS
    # --------------------------------------------------------

    raw_top1_indices = probabilities.argmax(axis=1)

    raw_top1_categories = np.array([
        imagenet_to_human.get(
            int(index),
            "unmapped"
        )
        for index in raw_top1_indices
    ])

    sum_predictions = balanced_mapping_predictions(
        category_sums, 0
    )

    max_scores = np.column_stack([
        probabilities[
            :, AI_CATEGORY_MAPPING[category]
        ].max(axis=1)
        for category in BIAS_CATEGORIES
    ])

    max_predictions = np.asarray(
        BIAS_CATEGORIES
    )[
        np.flip(
            np.argsort(max_scores, axis=1),
            axis=1
        )[:, 0]
    ]

    true_category_indices = np.array([
        BIAS_CATEGORIES.index(category)
        for category in true_labels
    ])

    diagnostic = predictions_df[
        IP_KEYS + ["split", "image_path"]
    ].copy()

    diagnostic["model"] = model_name
    diagnostic["mean_prediction"] = mean_predictions
    diagnostic["sum_prediction"] = sum_predictions
    diagnostic["max_prediction"] = max_predictions
    diagnostic["raw_top1_index"] = raw_top1_indices
    diagnostic["raw_top1_category"] = raw_top1_categories

    diagnostic["raw_top1_probability"] = probabilities[
        np.arange(len(probabilities)),
        raw_top1_indices
    ]

    diagnostic["mapped_probability_mass"] = (
        category_sums.sum(axis=1)
    )

    diagnostic["true_category_sum"] = category_sums[
        np.arange(len(probabilities)),
        true_category_indices
    ]

    diagnostic["clock_sum"] = (
        category_sums[:, clock_index]
    )

    diagnostic["clock_mean"] = (
        mean_scores[:, clock_index]
    )

    diagnostic["knife_sum"] = (
        category_sums[:, knife_index]
    )

    diagnostic["knife_mean"] = (
        mean_scores[:, knife_index]
    )

    diagnostic = diagnostic.loc[
        development_mask
    ].copy()

    for target in ["clock", "knife"]:

        wrong_target = diagnostic.loc[
            diagnostic["category"].ne(target)
            & diagnostic["mean_prediction"].eq(target)
        ].copy()

        wrong_target["target_category"] = target

        wrong_target["raw_top1_matches_target"] = (
            wrong_target["raw_top1_category"].eq(target)
        )

        wrong_target["sum_retains_target"] = (
            wrong_target["sum_prediction"].eq(target)
        )

        wrong_target["max_retains_target"] = (
            wrong_target["max_prediction"].eq(target)
        )

        wrong_target["sum_recovers_true_category"] = (
            wrong_target["sum_prediction"]
            == wrong_target["category"]
        )

        wrong_target["max_recovers_true_category"] = (
            wrong_target["max_prediction"]
            == wrong_target["category"]
        )

        bias_diagnostic_parts.append(wrong_target)

        condition_frame = diagnostic.copy()

        condition_frame["eligible"] = (
            condition_frame["category"].ne(target)
        )

        condition_frame["false_target"] = (
            condition_frame["eligible"]
            & condition_frame["mean_prediction"].eq(target)
        )

        condition_summary = (
            condition_frame.groupby([
                "dataset",
                "condition_normalized"
            ])
            .agg(
                eligible_images=("eligible", "sum"),
                false_predictions=("false_target", "sum")
            )
            .reset_index()
        )

        condition_summary["false_positive_rate"] = (
            condition_summary["false_predictions"]
            / condition_summary["eligible_images"]
        )

        condition_summary["model"] = model_name
        condition_summary["target_category"] = target

        bias_condition_parts.append(condition_summary)

    # --------------------------------------------------------
    # 6. TRAINING GRID SEARCH
    # --------------------------------------------------------

    model_grid_records = []

    for alpha in ALPHA_GRID:

        train_predictions = balanced_mapping_predictions(
            category_sums[train_mask],
            float(alpha)
        )

        train_metrics = calculate_bias_metrics(
            true_labels[train_mask],
            train_predictions
        )

        record = {
            "model": model_name,
            "alpha": float(alpha),
            "split": "train",
            **train_metrics
        }

        model_grid_records.append(record)
        optimization_records.append(record)

    model_train_grid = pd.DataFrame(
        model_grid_records
    )

    # Select the three strongest training candidates.
    # Macro F1 is the primary objective.
    # Accuracy is the secondary objective.
    # Prefer the original method when scores are tied.

    shortlisted_alphas = (
        model_train_grid.sort_values(
            ["macro_f1", "accuracy", "alpha"],
            ascending=[False, False, False]
        )
        .head(3)["alpha"]
        .tolist()
    )

    # Always retain the original Mean baseline.
    shortlisted_alphas = sorted(
        set(shortlisted_alphas + [1.0])
    )

    # --------------------------------------------------------
    # 7. VALIDATION-BASED METHOD SELECTION
    # --------------------------------------------------------

    validation_records = []

    for alpha in shortlisted_alphas:

        val_predictions = balanced_mapping_predictions(
            category_sums[val_mask],
            float(alpha)
        )

        val_metrics = calculate_bias_metrics(
            true_labels[val_mask],
            val_predictions
        )

        record = {
            "model": model_name,
            "alpha": float(alpha),
            "split": "validation",
            **val_metrics
        }

        validation_records.append(record)
        optimization_records.append(record)

    model_validation_grid = pd.DataFrame(
        validation_records
    )

    baseline_row = model_validation_grid.loc[
        model_validation_grid["alpha"].eq(1)
    ].iloc[0]

    # A candidate must not reduce accuracy or Macro F1.
    # It must also reduce false clock predictions
    # without increasing false knife predictions.

    eligible_candidates = model_validation_grid.loc[

        model_validation_grid["alpha"].ne(1)

        & (
            model_validation_grid["accuracy"]
            >= baseline_row["accuracy"]
        )

        & (
            model_validation_grid["macro_f1"]
            >= baseline_row["macro_f1"]
        )

        & (
            model_validation_grid["clock_false_predictions"]
            < baseline_row["clock_false_predictions"]
        )

        & (
            model_validation_grid["knife_false_predictions"]
            <= baseline_row["knife_false_predictions"]
        )
    ]

    if len(eligible_candidates) > 0:

        selected_row = (
            eligible_candidates.sort_values(
                [
                    "macro_f1",
                    "accuracy",
                    "clock_false_predictions",
                    "alpha"
                ],
                ascending=[False, False, True, False]
            ).iloc[0]
        )

        selection_status = "Candidate improvement"

    else:

        selected_row = baseline_row

        selection_status = "Baseline retained"

    selected_alpha = float(
        selected_row["alpha"]
    )

    selected_mapping_records.append({
        "model": model_name,

        "selected_alpha": selected_alpha,

        "status": selection_status,

        "baseline_accuracy":
            float(baseline_row["accuracy"]),

        "selected_accuracy":
            float(selected_row["accuracy"]),

        "baseline_macro_f1":
            float(baseline_row["macro_f1"]),

        "selected_macro_f1":
            float(selected_row["macro_f1"]),

        "baseline_false_clock":
            int(baseline_row["clock_false_predictions"]),

        "selected_false_clock":
            int(selected_row["clock_false_predictions"]),

        "baseline_false_knife":
            int(baseline_row["knife_false_predictions"]),

        "selected_false_knife":
            int(selected_row["knife_false_predictions"])
    })

    # --------------------------------------------------------
    # 8. VALIDATION PREDICTION COMPARISON
    # --------------------------------------------------------

    selected_predictions = balanced_mapping_predictions(
        category_sums[val_mask],
        selected_alpha
    )

    comparison = predictions_df.loc[
        val_mask,
        IP_KEYS + ["split"]
    ].copy()

    comparison["model"] = model_name
    comparison["selected_alpha"] = selected_alpha

    comparison["baseline_prediction"] = (
        mean_predictions[val_mask]
    )

    comparison["selected_prediction"] = (
        selected_predictions
    )

    comparison["baseline_correct"] = (
        comparison["baseline_prediction"]
        == comparison["category"]
    )

    comparison["selected_correct"] = (
        comparison["selected_prediction"]
        == comparison["category"]
    )

    comparison["prediction_changed"] = (
        comparison["baseline_prediction"]
        != comparison["selected_prediction"]
    )

    comparison["error_corrected"] = (
        ~comparison["baseline_correct"]
        & comparison["selected_correct"]
    )

    comparison["new_error_created"] = (
        comparison["baseline_correct"]
        & ~comparison["selected_correct"]
    )

    validation_comparison_parts.append(comparison)

    # Compare every category, not only clock and knife.

    for method, labels in [
        ("Mean baseline", mean_predictions[val_mask]),
        ("Selected mapping", selected_predictions)
    ]:

        class_frame = pd.DataFrame({
            "category": BIAS_CATEGORIES,

            "precision": precision_score(
                true_labels[val_mask],
                labels,
                labels=BIAS_CATEGORIES,
                average=None,
                zero_division=0
            ),

            "recall": recall_score(
                true_labels[val_mask],
                labels,
                labels=BIAS_CATEGORIES,
                average=None,
                zero_division=0
            ),

            "f1": f1_score(
                true_labels[val_mask],
                labels,
                labels=BIAS_CATEGORIES,
                average=None,
                zero_division=0
            )
        })

        class_frame["model"] = model_name
        class_frame["method"] = method

        bias_category_parts.append(class_frame)

    print("Mean predictions reproduced: 7360 / 7360")
    print("Selected alpha:", selected_alpha)
    print("Selection status:", selection_status)

    print(
        "Validation accuracy:",
        round(baseline_row["accuracy"] * 100, 3),
        "->",
        round(selected_row["accuracy"] * 100, 3)
    )

    print(
        "False clock predictions:",
        int(baseline_row["clock_false_predictions"]),
        "->",
        int(selected_row["clock_false_predictions"])
    )

    del probabilities, original_scores, max_scores

# ------------------------------------------------------------
# 9. COMBINE RESULTS
# ------------------------------------------------------------

bias_diagnostic_df = pd.concat(
    bias_diagnostic_parts,
    ignore_index=True
)

bias_condition_df = pd.concat(
    bias_condition_parts,
    ignore_index=True
)

bias_category_df = pd.concat(
    bias_category_parts,
    ignore_index=True
)

mapping_optimization_df = pd.DataFrame(
    optimization_records
)

selected_mapping_df = pd.DataFrame(
    selected_mapping_records
)

mapping_validation_comparison_df = pd.concat(
    validation_comparison_parts,
    ignore_index=True
)

bias_origin_summary_df = (
    bias_diagnostic_df.groupby([
        "model",
        "target_category"
    ])
    .agg(
        false_target_predictions=("source_id", "size"),

        raw_top1_matches_target=(
            "raw_top1_matches_target", "mean"
        ),

        sum_retains_target=(
            "sum_retains_target", "mean"
        ),

        max_retains_target=(
            "max_retains_target", "mean"
        ),

        sum_recovers_true_category=(
            "sum_recovers_true_category", "mean"
        ),

        max_recovers_true_category=(
            "max_recovers_true_category", "mean"
        ),

        median_mapped_probability_mass=(
            "mapped_probability_mass", "median"
        )
    )
    .reset_index()
)

selected_mapping_df["accuracy_change_pp"] = (
    selected_mapping_df["selected_accuracy"]
    - selected_mapping_df["baseline_accuracy"]
) * 100

selected_mapping_df["macro_f1_change_pp"] = (
    selected_mapping_df["selected_macro_f1"]
    - selected_mapping_df["baseline_macro_f1"]
) * 100

selected_mapping_df["false_clock_reduction"] = (
    selected_mapping_df["baseline_false_clock"]
    - selected_mapping_df["selected_false_clock"]
)

selected_mapping_df["false_knife_reduction"] = (
    selected_mapping_df["baseline_false_knife"]
    - selected_mapping_df["selected_false_knife"]
)

mapping_error_change_df = (
    mapping_validation_comparison_df.groupby("model")
    .agg(
        changed_predictions=("prediction_changed", "sum"),
        corrected_errors=("error_corrected", "sum"),
        new_errors=("new_error_created", "sum")
    )
    .reset_index()
)

# ------------------------------------------------------------
# 10. RESULTS
# ------------------------------------------------------------

print("\nSYSTEMATIC PREDICTION BIAS ORIGIN")

display(bias_origin_summary_df.round(4))

print("\nSELECTED CATEGORY MAPPING PARAMETERS")

display(selected_mapping_df.round(4))

print("\nCORRECTED AND NEWLY CREATED ERRORS")

display(mapping_error_change_df)

print("\nCATEGORY-LEVEL VALIDATION PERFORMANCE")

display(
    bias_category_df.loc[
        bias_category_df["category"].isin([
            "clock", "knife", "dog", "bird"
        ])
    ].round(4)
)

# ------------------------------------------------------------
# 11. VISUALIZATIONS
# ------------------------------------------------------------

def save_bias_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "svg"]:

        fig.savefig(
            BIAS_FIGURE_DIR / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()
    plt.close(fig)


# Training optimization curves

fig, ax = plt.subplots(figsize=(11, 6))

sns.lineplot(
    data=mapping_optimization_df.loc[
        mapping_optimization_df["split"].eq("train")
    ],
    x="alpha",
    y="macro_f1",
    hue="model",
    marker="o",
    ax=ax
)

ax.set_title("Training Macro F1 Across Mapping Parameters")
ax.set_xlabel("Category balancing parameter (alpha)")
ax.set_ylabel("Macro F1")
ax.grid(alpha=0.2)

save_bias_figure(
    fig,
    "001_mapping_optimization_curves"
)

# False clock predictions before and after optimization

clock_comparison_plot = selected_mapping_df.melt(
    id_vars="model",
    value_vars=[
        "baseline_false_clock",
        "selected_false_clock"
    ],
    var_name="method",
    value_name="false_clock_predictions"
)

fig, ax = plt.subplots(figsize=(11, 6))

sns.barplot(
    data=clock_comparison_plot,
    x="model",
    y="false_clock_predictions",
    hue="method",
    errorbar=None,
    ax=ax
)

for container in ax.containers:
    ax.bar_label(container, fmt="%d")

ax.set_title("False Clock Predictions on Validation Data")
ax.set_ylabel("False clock predictions")
ax.tick_params(axis="x", rotation=15)

save_bias_figure(
    fig,
    "002_false_clock_comparison"
)

# Validation performance change

performance_plot = selected_mapping_df.melt(
    id_vars="model",
    value_vars=[
        "accuracy_change_pp",
        "macro_f1_change_pp"
    ],
    var_name="metric",
    value_name="change_pp"
)

fig, ax = plt.subplots(figsize=(11, 6))

sns.barplot(
    data=performance_plot,
    x="model",
    y="change_pp",
    hue="metric",
    errorbar=None,
    ax=ax
)

ax.axhline(0, color="black", linewidth=1)
ax.set_title("Validation Performance Change")
ax.set_ylabel("Change (percentage points)")
ax.tick_params(axis="x", rotation=15)

save_bias_figure(
    fig,
    "003_validation_performance_change"
)

# ------------------------------------------------------------
# 12. SAVE RESULTS
# ------------------------------------------------------------

bias_tables = {
    "001_bias_origin_summary":
        bias_origin_summary_df,

    "002_condition_level_bias":
        bias_condition_df,

    "003_mapping_optimization":
        mapping_optimization_df,

    "004_selected_mapping_parameters":
        selected_mapping_df,

    "005_validation_category_metrics":
        bias_category_df,

    "006_validation_error_changes":
        mapping_error_change_df
}

for name, table in bias_tables.items():

    table.to_csv(
        BIAS_TABLE_DIR / f"{name}.csv",
        index=False
    )

bias_diagnostic_df.to_parquet(
    BIAS_TABLE_DIR / "systematic_error_details.parquet",
    index=False
)

mapping_validation_comparison_df.to_parquet(
    BIAS_TABLE_DIR / "validation_prediction_comparison.parquet",
    index=False
)

# ------------------------------------------------------------
# 13. FINAL VALIDATION
# ------------------------------------------------------------

assert len(selected_mapping_df) == 5

assert len(mapping_validation_comparison_df) == 5520

assert not bias_diagnostic_df["split"].eq("test").any()

assert not mapping_optimization_df["split"].eq("test").any()

assert not mapping_validation_comparison_df[
    "split"
].eq("test").any()

assert (
    selected_mapping_df["accuracy_change_pp"] >= -1e-10
).all()

assert (
    selected_mapping_df["macro_f1_change_pp"] >= -1e-10
).all()

assert (
    selected_mapping_df["false_clock_reduction"] >= 0
).all()

assert (
    selected_mapping_df["false_knife_reduction"] >= 0
).all()

print("\n" + "=" * 65)
print("SYSTEMATIC BIAS OPTIMIZATION SUMMARY")
print("=" * 65)

print("Models preserved:", len(BIAS_MODELS))
print("Original predictions reproduced:", 36800)
print("Training alpha candidates per model:", len(ALPHA_GRID))
print("Training images per model:", 5160)
print("Validation images per model:", 1104)

print(
    "Models with candidate improvements:",
    selected_mapping_df["status"]
    .eq("Candidate improvement").sum()
)

print(
    "Models retaining baseline:",
    selected_mapping_df["status"]
    .eq("Baseline retained").sum()
)

print(
    "Total false clock reduction on validation:",
    selected_mapping_df["false_clock_reduction"].sum()
)

print(
    "Total false knife reduction on validation:",
    selected_mapping_df["false_knife_reduction"].sum()
)

print("Test images used for parameter selection: 0")
print("New GPU inference: 0")
print("Original predictions modified: 0")
print("Original features modified: 0")

print(
    "Elapsed seconds:",
    round(time.perf_counter() - bias_start, 2)
)

print("\nCATEGORY BIAS OPTIMIZATION COMPLETED")
