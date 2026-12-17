# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 319
# ============================================================
# BIAS-AWARE CATEGORY OPTIMIZATION
# ============================================================

import time
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.optimize import minimize

bias_aware_start = time.perf_counter()

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

BA_DIR = AUDIT_DIR / "bias_aware_optimization"
BA_TABLE_DIR = BA_DIR / "tables"
BA_FIGURE_DIR = BA_DIR / "figures"
BA_PARAMETER_DIR = BA_DIR / "parameters"

for directory in [
    BA_TABLE_DIR,
    BA_FIGURE_DIR,
    BA_PARAMETER_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

BA_SEEDS = [42, 123, 2026]

BA_CONFIGS = [
    {"lambda": 0.01, "beta": 0.1, "gamma": 1.0},
    {"lambda": 0.01, "beta": 0.3, "gamma": 1.0},
    {"lambda": 0.01, "beta": 0.5, "gamma": 2.0},
    {"lambda": 0.01, "beta": 1.0, "gamma": 2.0},
    {"lambda": 0.1, "beta": 0.3, "gamma": 2.0},
    {"lambda": 0.1, "beta": 0.5, "gamma": 5.0},
    {"lambda": 0.1, "beta": 1.0, "gamma": 5.0},
    {"lambda": 0.1, "beta": 2.0, "gamma": 10.0}
]

BA_DEVICE = torch.device("cpu")
BA_DTYPE = torch.float64

BA_N_CLASSES = len(CAL_CATEGORIES)
BA_N_PARAMETERS = 1 + 2 * BA_N_CLASSES

BA_CLOCK = CAL_CATEGORIES.index("clock")
BA_KNIFE = CAL_CATEGORIES.index("knife")

BA_MAX_DROP = 0.05
BA_EPS = 1e-12

ba_runs = []
ba_candidates = []
ba_selected = []
ba_class_parts = []
ba_prediction_parts = []
ba_learning_records = []

assert BA_N_CLASSES == 16
assert len(CAL_MODELS) == 5

print("Models:", len(CAL_MODELS))
print("Configurations:", len(BA_CONFIGS))
print("Seeds:", BA_SEEDS)
print("Device:", BA_DEVICE)

# ------------------------------------------------------------
# 2. DIFFERENTIABLE CATEGORY SCORES
# ------------------------------------------------------------

ba_log_counts = torch.tensor(
    CAL_LOG_COUNTS,
    dtype=BA_DTYPE,
    device=BA_DEVICE
)


def ba_scores(sums, parameters):

    alpha = parameters[0]

    category_bias = parameters[
        1:1 + BA_N_CLASSES
    ]

    adaptive_weights = parameters[
        1 + BA_N_CLASSES:
    ]

    mapped_mass = sums.sum(
        dim=1,
        keepdim=True
    ).clamp(0, 1)

    return (
        torch.log(sums + BA_EPS)
        - alpha * ba_log_counts
        + category_bias
        + (1 - mapped_mass) * adaptive_weights
    )


# ------------------------------------------------------------
# 3. SOFT CLASSIFICATION METRICS
# ------------------------------------------------------------

def ba_soft_metrics(probabilities, one_hot):

    true_positive = (
        probabilities * one_hot
    ).sum(dim=0)

    false_positive = (
        probabilities * (1 - one_hot)
    ).sum(dim=0)

    support = one_hot.sum(dim=0)

    predicted_count = probabilities.sum(dim=0)

    precision = (
        true_positive
        / (predicted_count + BA_EPS)
    )

    recall = (
        true_positive
        / (support + BA_EPS)
    )

    false_positive_rate = (
        false_positive
        / (
            len(one_hot)
            - support
            + BA_EPS
        )
    )

    return precision, recall, false_positive_rate


# ------------------------------------------------------------
# 4. TRAINING DATA PREPARATION
# ------------------------------------------------------------

def ba_prepare_training(sums, indices):

    sums_tensor = torch.tensor(
        sums,
        dtype=BA_DTYPE,
        device=BA_DEVICE
    )

    indices_tensor = torch.tensor(
        indices,
        dtype=torch.long,
        device=BA_DEVICE
    )

    one_hot = torch.nn.functional.one_hot(
        indices_tensor,
        num_classes=BA_N_CLASSES
    ).to(BA_DTYPE)

    reference = torch.zeros(
        BA_N_PARAMETERS,
        dtype=BA_DTYPE
    )

    reference[0] = 1.0

    with torch.no_grad():

        baseline_probabilities = torch.softmax(
            ba_scores(
                sums_tensor,
                reference
            ),
            dim=1
        )

        baseline_precision, baseline_recall, _ = (
            ba_soft_metrics(
                baseline_probabilities,
                one_hot
            )
        )

    return {
        "sums": sums_tensor,
        "indices": indices_tensor,
        "one_hot": one_hot,
        "reference": reference,
        "baseline_precision": baseline_precision,
        "baseline_recall": baseline_recall
    }


# ------------------------------------------------------------
# 5. BIAS-AWARE LOSS FUNCTION
# ------------------------------------------------------------

def ba_objective(parameters, data, config):

    theta = torch.tensor(
        parameters,
        dtype=BA_DTYPE,
        device=BA_DEVICE,
        requires_grad=True
    )

    scores = ba_scores(
        data["sums"],
        theta
    )

    probabilities = torch.softmax(
        scores,
        dim=1
    )

    # Cross-entropy

    ce_loss = torch.nn.functional.cross_entropy(
        scores,
        data["indices"]
    )

    # Regularization towards original Mean mapping

    l2_loss = 0.5 * (
        (theta - data["reference"]) ** 2
    ).sum()

    # Differentiable category metrics

    precision, recall, fpr = ba_soft_metrics(
        probabilities,
        data["one_hot"]
    )

    # Penalize false positive rates for clock and knife

    fp_loss = (
        fpr[BA_CLOCK]
        + fpr[BA_KNIFE]
    ) / 2

    # Protect all sixteen categories.
    # Penalize drops beyond the permitted tolerance.

    precision_violation = torch.relu(
        data["baseline_precision"]
        - precision
        - BA_MAX_DROP
    )

    recall_violation = torch.relu(
        data["baseline_recall"]
        - recall
        - BA_MAX_DROP
    )

    protection_loss = (
        precision_violation.square().sum()
        + recall_violation.square().sum()
    )

    loss = (
        ce_loss
        + config["lambda"] * l2_loss
        + config["beta"] * fp_loss
        + config["gamma"] * protection_loss
    )

    loss.backward()

    return (
        float(loss.detach()),
        theta.grad.detach().numpy().copy()
    )


# ------------------------------------------------------------
# 6. NUMERICAL GRADIENT CHECK
# ------------------------------------------------------------

ba_rng = np.random.default_rng(42)

ba_synthetic_sums = ba_rng.uniform(
    0.001,
    1,
    size=(64, 16)
)

ba_synthetic_sums /= (
    ba_synthetic_sums.sum(
        axis=1,
        keepdims=True
    ) * 2
)

ba_synthetic_labels = np.tile(
    np.arange(16),
    4
)

ba_synthetic_data = ba_prepare_training(
    ba_synthetic_sums,
    ba_synthetic_labels
)

ba_test_parameters = ba_rng.normal(
    0,
    0.1,
    size=BA_N_PARAMETERS
)

ba_test_parameters[0] = 0.8

_, ba_analytical_gradient = ba_objective(
    ba_test_parameters,
    ba_synthetic_data,
    BA_CONFIGS[0]
)

ba_numerical_gradient = np.zeros(
    BA_N_PARAMETERS
)

for index in range(BA_N_PARAMETERS):

    positive = ba_test_parameters.copy()
    negative = ba_test_parameters.copy()

    positive[index] += 1e-6
    negative[index] -= 1e-6

    positive_loss, _ = ba_objective(
        positive,
        ba_synthetic_data,
        BA_CONFIGS[0]
    )

    negative_loss, _ = ba_objective(
        negative,
        ba_synthetic_data,
        BA_CONFIGS[0]
    )

    ba_numerical_gradient[index] = (
        positive_loss - negative_loss
    ) / 2e-6

ba_gradient_error = np.max(
    np.abs(
        ba_analytical_gradient
        - ba_numerical_gradient
    )
)

assert ba_gradient_error < 1e-5

print("Gradient validation: PASSED")
print("Maximum gradient error:", ba_gradient_error)

# ------------------------------------------------------------
# 7. OPTIMIZATION FUNCTION
# ------------------------------------------------------------

def ba_fit(data, config, seed):

    rng = np.random.default_rng(seed)

    initial = rng.normal(
        0,
        0.05,
        size=BA_N_PARAMETERS
    )

    initial[0] = rng.uniform(
        0.5,
        1.0
    )

    bounds = (
        [(0.0, 1.0)]
        + [(-3.0, 3.0)] * (
            BA_N_PARAMETERS - 1
        )
    )

    history = [
        ba_objective(
            initial,
            data,
            config
        )[0]
    ]

    def callback(parameters):

        loss, _ = ba_objective(
            parameters,
            data,
            config
        )

        history.append(loss)

    result = minimize(
        ba_objective,
        initial,
        args=(data, config),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        callback=callback,
        options={
            "maxiter": 200,
            "ftol": 1e-9,
            "gtol": 1e-6
        }
    )

    assert np.isfinite(result.x).all()
    assert np.isfinite(result.fun)

    return result, history


# ------------------------------------------------------------
# 8. FIVE-MODEL EXPERIMENT
# ------------------------------------------------------------

for model_name in CAL_MODELS:

    print("\n" + "=" * 65)
    print("MODEL:", model_name)
    print("=" * 65)

    model_dir = AI_PREDICTION_DIR / model_name

    model_df = pd.read_parquet(
        model_dir / "predictions.parquet"
    )

    row_order = pd.read_csv(
        model_dir / "output_row_order.csv",
        dtype=str,
        keep_default_na=False
    )

    pd.testing.assert_frame_equal(
        model_df[
            IP_KEYS + ["split"]
        ].astype(str).reset_index(drop=True),

        row_order[
            IP_KEYS + ["split"]
        ].astype(str).reset_index(drop=True)
    )

    train_mask = model_df[
        "split"
    ].eq("train").to_numpy()

    val_mask = model_df[
        "split"
    ].isin(["val", "validation"]).to_numpy()

    test_mask = model_df[
        "split"
    ].eq("test").to_numpy()

    assert train_mask.sum() == 5160
    assert val_mask.sum() == 1104
    assert test_mask.sum() == 1096

    train_sources = set(
        model_df.loc[
            train_mask, "source_id"
        ]
    )

    val_sources = set(
        model_df.loc[
            val_mask, "source_id"
        ]
    )

    test_sources = set(
        model_df.loc[
            test_mask, "source_id"
        ]
    )

    assert train_sources.isdisjoint(val_sources)
    assert train_sources.isdisjoint(test_sources)
    assert val_sources.isdisjoint(test_sources)

    with np.load(
        model_dir / "model_outputs.npz"
    ) as outputs:

        probabilities = outputs["probabilities"]

    assert probabilities.shape == (7360, 1000)

    train_sums = calibration_category_sums(
        probabilities[train_mask]
    )

    val_sums = calibration_category_sums(
        probabilities[val_mask]
    )

    del probabilities

    train_labels = model_df.loc[
        train_mask,
        "category"
    ].to_numpy()

    val_labels = model_df.loc[
        val_mask,
        "category"
    ].to_numpy()

    train_indices = np.array([
        CAL_CATEGORY_INDEX[label]
        for label in train_labels
    ])

    assert len(np.unique(train_indices)) == 16
    assert len(np.unique(val_labels)) == 16

    train_data = ba_prepare_training(
        train_sums,
        train_indices
    )

    # --------------------------------------------------------
    # 9. BASELINE
    # --------------------------------------------------------

    baseline_predictions = original_mean_predict(
        val_sums
    )

    np.testing.assert_array_equal(
        baseline_predictions,

        model_df.loc[
            val_mask,
            "predicted_category"
        ].to_numpy()
    )

    baseline_metrics = calibration_metrics(
        val_labels,
        baseline_predictions
    )

    baseline_classes = calibration_class_metrics(
        val_labels,
        baseline_predictions
    )

    model_candidates = []

    # --------------------------------------------------------
    # 10. CONFIGURATION AND SEED SEARCH
    # --------------------------------------------------------

    for config_id, config in enumerate(
        BA_CONFIGS,
        start=1
    ):

        parameters_list = []
        seed_metrics = []
        convergence = []

        for seed in BA_SEEDS:

            result, history = ba_fit(
                train_data,
                config,
                seed
            )

            predictions = calibration_predict(
                val_sums,
                result.x,
                adaptive=True
            )

            metrics = calibration_metrics(
                val_labels,
                predictions
            )

            parameters_list.append(
                result.x.copy()
            )

            seed_metrics.append(metrics)

            convergence.append(
                bool(result.success)
            )

            ba_runs.append({
                "model": model_name,
                "config_id": config_id,
                "seed": seed,
                **config,
                "converged": bool(result.success),
                "iterations": int(result.nit),
                "training_loss": float(result.fun),
                **metrics
            })

            for iteration, loss in enumerate(
                history
            ):

                ba_learning_records.append({
                    "model": model_name,
                    "config_id": config_id,
                    "seed": seed,
                    "iteration": iteration,
                    "loss": loss
                })

        averaged_parameters = np.mean(
            parameters_list,
            axis=0
        )

        candidate_predictions = calibration_predict(
            val_sums,
            averaged_parameters,
            adaptive=True
        )

        metrics = calibration_metrics(
            val_labels,
            candidate_predictions
        )

        classes = calibration_class_metrics(
            val_labels,
            candidate_predictions
        )

        precision_changes = (
            classes["precision"]
            - baseline_classes["precision"]
        )

        recall_changes = (
            classes["recall"]
            - baseline_classes["recall"]
        )

        # ----------------------------------------------------
        # 11. HARD ACCEPTANCE CRITERIA
        # ----------------------------------------------------

        checks = {

            "convergence_pass":
                all(convergence),

            "accuracy_pass":
                metrics["accuracy"]
                >= baseline_metrics["accuracy"],

            "macro_f1_pass":
                metrics["macro_f1"]
                >= baseline_metrics["macro_f1"],

            "clock_pass":
                metrics["false_clock"]
                < baseline_metrics["false_clock"],

            "knife_pass":
                metrics["false_knife"]
                <= baseline_metrics["false_knife"],

            "precision_pass":
                precision_changes.min()
                >= -BA_MAX_DROP - 1e-10,

            "recall_pass":
                recall_changes.min()
                >= -BA_MAX_DROP - 1e-10
        }

        accepted = bool(
            all(checks.values())
        )

        record = {
            "model": model_name,
            "config_id": config_id,
            **config,
            **metrics,
            **checks,

            "alpha": float(
                averaged_parameters[0]
            ),

            "accuracy_change_pp": (
                metrics["accuracy"]
                - baseline_metrics["accuracy"]
            ) * 100,

            "macro_f1_change_pp": (
                metrics["macro_f1"]
                - baseline_metrics["macro_f1"]
            ) * 100,

            "false_clock_reduction": (
                baseline_metrics["false_clock"]
                - metrics["false_clock"]
            ),

            "false_knife_reduction": (
                baseline_metrics["false_knife"]
                - metrics["false_knife"]
            ),

            "worst_precision_change_pp":
                float(precision_changes.min() * 100),

            "worst_recall_change_pp":
                float(recall_changes.min() * 100),

            "accuracy_seed_mean": np.mean([
                item["accuracy"]
                for item in seed_metrics
            ]),

            "accuracy_seed_std": np.std([
                item["accuracy"]
                for item in seed_metrics
            ], ddof=1),

            "macro_f1_seed_mean": np.mean([
                item["macro_f1"]
                for item in seed_metrics
            ]),

            "macro_f1_seed_std": np.std([
                item["macro_f1"]
                for item in seed_metrics
            ], ddof=1),

            "accepted": accepted
        }

        ba_candidates.append(record)

        model_candidates.append({
            **record,
            "parameters": averaged_parameters,
            "predictions": candidate_predictions,
            "classes": classes
        })

        failed_checks = [
            name
            for name, passed in checks.items()
            if not passed
        ]

        print(
            "Config:", config_id,
            "| Accuracy:",
            round(metrics["accuracy"] * 100, 2),
            "| False clock:",
            metrics["false_clock"],
            "| Accepted:", accepted
        )

        if failed_checks:
            print("Failed checks:", failed_checks)

    # --------------------------------------------------------
    # 12. SELECT FINAL CANDIDATE
    # --------------------------------------------------------

    accepted_candidates = [
        candidate
        for candidate in model_candidates
        if candidate["accepted"]
    ]

    if accepted_candidates:

        selected = sorted(
            accepted_candidates,
            key=lambda item: (
                -item["macro_f1"],
                -item["accuracy"],
                item["false_clock"],
                item["config_id"]
            )
        )[0]

        final_method = "Bias-Aware Calibration"

        final_parameters = selected[
            "parameters"
        ]

        final_predictions = selected[
            "predictions"
        ]

        final_config_id = selected[
            "config_id"
        ]

        final_adaptive = True

    else:

        final_method = "Original Mean"

        final_parameters = np.zeros(
            BA_N_PARAMETERS
        )

        final_parameters[0] = 1.0

        final_predictions = (
            baseline_predictions.copy()
        )

        final_config_id = None
        final_adaptive = False

    final_metrics = calibration_metrics(
        val_labels,
        final_predictions
    )

    final_classes = calibration_class_metrics(
        val_labels,
        final_predictions
    )

    # --------------------------------------------------------
    # 13. STORE MODEL RESULTS
    # --------------------------------------------------------

    ba_selected.append({
        "model": model_name,
        "method": final_method,
        "config_id": final_config_id,

        "baseline_accuracy":
            baseline_metrics["accuracy"],

        "selected_accuracy":
            final_metrics["accuracy"],

        "baseline_macro_f1":
            baseline_metrics["macro_f1"],

        "selected_macro_f1":
            final_metrics["macro_f1"],

        "baseline_false_clock":
            baseline_metrics["false_clock"],

        "selected_false_clock":
            final_metrics["false_clock"],

        "baseline_false_knife":
            baseline_metrics["false_knife"],

        "selected_false_knife":
            final_metrics["false_knife"],

        "worst_precision_change_pp": float(
            (
                final_classes["precision"]
                - baseline_classes["precision"]
            ).min() * 100
        ),

        "worst_recall_change_pp": float(
            (
                final_classes["recall"]
                - baseline_classes["recall"]
            ).min() * 100
        )
    })

    parameter_config = {
        "model": model_name,
        "method": final_method,
        "config_id": final_config_id,
        "adaptive": final_adaptive,
        "parameters": final_parameters.tolist(),
        "categories": CAL_CATEGORIES,
        "subclass_counts":
            CAL_SUBCLASS_COUNTS.tolist(),
        "epsilon": BA_EPS,
        "seeds": BA_SEEDS,
        "selection_split": "validation",
        "test_evaluated": False
    }

    with open(
        BA_PARAMETER_DIR / f"{model_name}.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            parameter_config,
            file,
            indent=2
        )

    # --------------------------------------------------------
    # 14. CATEGORY PERFORMANCE
    # --------------------------------------------------------

    for method, frame in [
        ("Original Mean", baseline_classes),
        ("Selected Method", final_classes)
    ]:

        frame = frame.copy()

        frame["model"] = model_name
        frame["method"] = method

        for metric in [
            "precision",
            "recall",
            "f1"
        ]:

            frame[f"{metric}_change_pp"] = (
                frame[metric]
                - baseline_classes[metric]
            ) * 100

        ba_class_parts.append(frame)

    # --------------------------------------------------------
    # 15. IMAGE-LEVEL COMPARISON
    # --------------------------------------------------------

    comparison = model_df.loc[
        val_mask,
        IP_KEYS + ["split"]
    ].copy()

    comparison["model"] = model_name

    comparison["baseline_prediction"] = (
        baseline_predictions
    )

    comparison["selected_prediction"] = (
        final_predictions
    )

    comparison["baseline_correct"] = (
        baseline_predictions == val_labels
    )

    comparison["selected_correct"] = (
        final_predictions == val_labels
    )

    comparison["error_corrected"] = (
        ~comparison["baseline_correct"]
        & comparison["selected_correct"]
    )

    comparison["new_error_created"] = (
        comparison["baseline_correct"]
        & ~comparison["selected_correct"]
    )

    ba_prediction_parts.append(comparison)

    print("\nSELECTED:", final_method)

# ------------------------------------------------------------
# 16. COMBINE RESULTS
# ------------------------------------------------------------

ba_runs_df = pd.DataFrame(ba_runs)

ba_candidates_df = pd.DataFrame(
    ba_candidates
)

ba_selected_df = pd.DataFrame(
    ba_selected
)

ba_class_df = pd.concat(
    ba_class_parts,
    ignore_index=True
)

ba_validation_df = pd.concat(
    ba_prediction_parts,
    ignore_index=True
)

ba_learning_df = pd.DataFrame(
    ba_learning_records
)

ba_selected_df["accuracy_change_pp"] = (
    ba_selected_df["selected_accuracy"]
    - ba_selected_df["baseline_accuracy"]
) * 100

ba_selected_df["macro_f1_change_pp"] = (
    ba_selected_df["selected_macro_f1"]
    - ba_selected_df["baseline_macro_f1"]
) * 100

ba_selected_df["false_clock_reduction"] = (
    ba_selected_df["baseline_false_clock"]
    - ba_selected_df["selected_false_clock"]
)

ba_selected_df["false_knife_reduction"] = (
    ba_selected_df["baseline_false_knife"]
    - ba_selected_df["selected_false_knife"]
)

ba_error_changes_df = (
    ba_validation_df.groupby("model")
    .agg(
        corrected_errors=("error_corrected", "sum"),
        new_errors=("new_error_created", "sum")
    )
    .reset_index()
)

# ------------------------------------------------------------
# 17. REJECTION REASON ANALYSIS
# ------------------------------------------------------------

check_columns = [
    "convergence_pass",
    "accuracy_pass",
    "macro_f1_pass",
    "clock_pass",
    "knife_pass",
    "precision_pass",
    "recall_pass"
]

ba_rejection_df = pd.DataFrame({

    "criterion": check_columns,

    "passed_candidates": [
        ba_candidates_df[column].sum()
        for column in check_columns
    ],

    "failed_candidates": [
        (~ba_candidates_df[column]).sum()
        for column in check_columns
    ]
})

# ------------------------------------------------------------
# 18. SEED STABILITY
# ------------------------------------------------------------

ba_stability_df = (
    ba_runs_df.groupby([
        "model",
        "config_id"
    ])
    .agg(
        runs=("seed", "size"),
        converged_runs=("converged", "sum"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std")
    )
    .reset_index()
)

assert ba_stability_df["runs"].eq(3).all()

# ------------------------------------------------------------
# 19. DISPLAY RESULTS
# ------------------------------------------------------------

print("\nBIAS-AWARE OPTIMIZATION CANDIDATES")

display(
    ba_candidates_df.round(5)
)

print("\nFINAL SELECTED METHODS")

display(
    ba_selected_df.round(5)
)

print("\nACCEPTANCE CRITERION ANALYSIS")

display(ba_rejection_df)

print("\nTHREE-SEED STABILITY")

display(
    ba_stability_df.round(6)
)

print("\nCATEGORY PERFORMANCE")

display(
    ba_class_df.loc[
        ba_class_df["category"].isin([
            "clock", "knife", "dog", "bird"
        ])
    ].round(4)
)

print("\nCORRECTED AND NEW ERRORS")

display(ba_error_changes_df)

# ------------------------------------------------------------
# 20. VISUALIZATION
# ------------------------------------------------------------

ba_saved_figures = []

def ba_save_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "svg"]:

        fig.savefig(
            BA_FIGURE_DIR / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

    ba_saved_figures.append(name)

    plt.show()
    plt.close(fig)


# Acceptance criteria

fig, ax = plt.subplots(figsize=(11, 6))

sns.barplot(
    data=ba_rejection_df,
    x="failed_candidates",
    y="criterion",
    color="#D55E00",
    ax=ax
)

ax.set_title("Candidate Rejection Reasons")
ax.set_xlabel("Number of failed candidates")
ax.set_ylabel("Acceptance criterion")

ba_save_figure(
    fig,
    "001_candidate_rejection_reasons"
)

# Accuracy versus false clock reduction

fig, ax = plt.subplots(figsize=(11, 7))

sns.scatterplot(
    data=ba_candidates_df,
    x="false_clock_reduction",
    y="accuracy_change_pp",
    hue="model",
    style="accepted",
    s=100,
    ax=ax
)

ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)

ax.set_title("Accuracy and Bias Reduction Trade-off")
ax.set_xlabel("Reduction in false clock predictions")
ax.set_ylabel("Accuracy change (pp)")

ba_save_figure(
    fig,
    "002_accuracy_bias_tradeoff"
)

# Selected category precision and recall changes

selected_classes = ba_class_df.loc[
    ba_class_df["method"].eq(
        "Selected Method"
    )
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(18, 9)
)

for ax, metric in zip(
    axes,
    ["precision", "recall"]
):

    matrix = selected_classes.pivot(
        index="category",
        columns="model",
        values=f"{metric}_change_pp"
    ).reindex(
        index=CAL_CATEGORIES,
        columns=CAL_MODELS
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt="+.1f",
        cmap="RdBu",
        center=0,
        ax=ax
    )

    ax.set_title(
        f"Category {metric.title()} Change (pp)"
    )

ba_save_figure(
    fig,
    "003_category_protection"
)

# Optimization convergence

fig, ax = plt.subplots(figsize=(12, 7))

sns.lineplot(
    data=ba_learning_df.loc[
        ba_learning_df["seed"].eq(42)
        & ba_learning_df["config_id"].eq(4)
    ],
    x="iteration",
    y="loss",
    hue="model",
    ax=ax
)

ax.set_title("Bias-Aware Optimization Convergence")
ax.set_ylabel("Training objective")

ba_save_figure(
    fig,
    "004_optimization_convergence"
)

# ------------------------------------------------------------
# 21. SAVE RESULTS
# ------------------------------------------------------------

ba_tables = {
    "001_seed_runs": ba_runs_df,
    "002_candidates": ba_candidates_df,
    "003_selected_methods": ba_selected_df,
    "004_category_metrics": ba_class_df,
    "005_rejection_reasons": ba_rejection_df,
    "006_seed_stability": ba_stability_df,
    "007_error_changes": ba_error_changes_df,
    "008_learning_history": ba_learning_df
}

for name, table in ba_tables.items():

    table.to_csv(
        BA_TABLE_DIR / f"{name}.csv",
        index=False
    )

ba_validation_df.to_parquet(
    BA_TABLE_DIR / "validation_predictions.parquet",
    index=False
)

# ------------------------------------------------------------
# 22. FINAL VALIDATION
# ------------------------------------------------------------

assert len(ba_runs_df) == 120
assert len(ba_candidates_df) == 40
assert len(ba_selected_df) == 5
assert len(ba_class_df) == 160
assert len(ba_validation_df) == 5520

assert not ba_validation_df[
    "split"
].eq("test").any()

assert (
    ba_selected_df["accuracy_change_pp"]
    >= -1e-10
).all()

assert (
    ba_selected_df["macro_f1_change_pp"]
    >= -1e-10
).all()

assert (
    ba_selected_df["false_clock_reduction"]
    >= 0
).all()

assert (
    ba_selected_df["false_knife_reduction"]
    >= 0
).all()

assert (
    ba_selected_df["worst_precision_change_pp"]
    >= -5.000001
).all()

assert (
    ba_selected_df["worst_recall_change_pp"]
    >= -5.000001
).all()

print("\n" + "=" * 65)
print("BIAS-AWARE OPTIMIZATION SUMMARY")
print("=" * 65)

print("Models preserved:", len(CAL_MODELS))
print("Gradient validation: PASSED")
print("Optimization runs:", len(ba_runs_df))

print(
    "Converged runs:",
    ba_runs_df["converged"].sum(),
    "/",
    len(ba_runs_df)
)

print(
    "Accepted candidates:",
    ba_candidates_df["accepted"].sum(),
    "/",
    len(ba_candidates_df)
)

print(
    "Models with accepted improvement:",
    ba_selected_df["method"]
    .eq("Bias-Aware Calibration").sum()
)

print(
    "False clock reduction:",
    ba_selected_df["false_clock_reduction"].sum()
)

print(
    "False knife reduction:",
    ba_selected_df["false_knife_reduction"].sum()
)

print(
    "Corrected errors:",
    ba_error_changes_df["corrected_errors"].sum()
)

print(
    "New errors:",
    ba_error_changes_df["new_errors"].sum()
)

print("Saved tables:", len(ba_tables))
print("Saved figures:", len(ba_saved_figures))
print("Test images used for optimization: 0")
print("Additional GPU inference: 0")
print("Original predictions modified: 0")

print(
    "Elapsed seconds:",
    round(
        time.perf_counter() - bias_aware_start,
        2
    )
)

print("\nBIAS-AWARE OPTIMIZATION COMPLETED")
