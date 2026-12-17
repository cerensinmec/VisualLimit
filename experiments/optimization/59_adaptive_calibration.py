# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 317
# ============================================================
# REGULARIZED ADAPTIVE CATEGORY CALIBRATION
# ============================================================

import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

calibration_start = time.perf_counter()

# ------------------------------------------------------------
# 1. EXPERIMENT CONFIGURATION
# ------------------------------------------------------------

CALIBRATION_DIR = AUDIT_DIR / "adaptive_calibration"

CALIBRATION_TABLE_DIR = CALIBRATION_DIR / "tables"
CALIBRATION_FIGURE_DIR = CALIBRATION_DIR / "figures"
CALIBRATION_PARAMETER_DIR = CALIBRATION_DIR / "parameters"

for directory in [
    CALIBRATION_TABLE_DIR,
    CALIBRATION_FIGURE_DIR,
    CALIBRATION_PARAMETER_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

CAL_CATEGORIES = list(AI_CATEGORY_ORDER)
CAL_MODELS = list(AI_MODEL_CONFIGS)

CAL_SEEDS = [42, 123, 2026]

CAL_REGULARIZATION = [
    0.001,
    0.01,
    0.1,
    1.0
]

CAL_METHODS = [
    "Regularized Calibration",
    "Adaptive Calibration"
]

CAL_MAX_CATEGORY_DROP = 0.05
CAL_EPS = 1e-12
CAL_N_CLASSES = len(CAL_CATEGORIES)

CAL_CATEGORY_INDEX = {
    category: index
    for index, category in enumerate(CAL_CATEGORIES)
}

CAL_SUBCLASS_COUNTS = np.array([
    len(AI_CATEGORY_MAPPING[category])
    for category in CAL_CATEGORIES
], dtype=np.float64)

CAL_LOG_COUNTS = np.log(CAL_SUBCLASS_COUNTS)

assert CAL_N_CLASSES == 16
assert len(CAL_MODELS) == 5
assert (CAL_SUBCLASS_COUNTS > 0).all()

calibration_run_records = []
calibration_candidate_records = []
calibration_selected_records = []
calibration_category_parts = []
calibration_prediction_parts = []
calibration_parameter_records = []
calibration_learning_records = []

print("Models:", len(CAL_MODELS))
print("Categories:", CAL_N_CLASSES)
print("Seeds:", CAL_SEEDS)
print("Regularization candidates:", CAL_REGULARIZATION)

# ------------------------------------------------------------
# 2. CATEGORY PROBABILITY SUMS
# ------------------------------------------------------------

def calibration_category_sums(probabilities):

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

    sums = np.column_stack([
        probabilities[
            :, AI_CATEGORY_MAPPING[category]
        ].sum(axis=1)
        for category in CAL_CATEGORIES
    ])

    assert (sums >= 0).all()
    assert (sums.sum(axis=1) <= 1 + 1e-6).all()

    return sums


# ------------------------------------------------------------
# 3. CALIBRATION SCORE FUNCTION
# ------------------------------------------------------------

def calibration_scores(
    category_sums,
    parameters,
    adaptive=False
):

    alpha = parameters[0]

    category_bias = parameters[
        1:1 + CAL_N_CLASSES
    ]

    scores = (
        np.log(category_sums + CAL_EPS)
        - alpha * CAL_LOG_COUNTS[None, :]
        + category_bias[None, :]
    )

    if adaptive:

        adaptive_weights = parameters[
            1 + CAL_N_CLASSES:
        ]

        mapped_mass = np.clip(
            category_sums.sum(axis=1),
            0,
            1
        )

        uncertainty_proxy = 1 - mapped_mass

        scores += (
            uncertainty_proxy[:, None]
            * adaptive_weights[None, :]
        )

    return scores


def calibration_predict(
    category_sums,
    parameters,
    adaptive=False
):

    scores = calibration_scores(
        category_sums,
        parameters,
        adaptive=adaptive
    )

    indices = np.flip(
        np.argsort(scores, axis=1),
        axis=1
    )[:, 0]

    return np.asarray(CAL_CATEGORIES)[indices]


def original_mean_predict(category_sums):

    scores = (
        category_sums
        / CAL_SUBCLASS_COUNTS[None, :]
    )

    indices = np.flip(
        np.argsort(scores, axis=1),
        axis=1
    )[:, 0]

    return np.asarray(CAL_CATEGORIES)[indices]


# ------------------------------------------------------------
# 4. REGULARIZED CROSS-ENTROPY OBJECTIVE
# ------------------------------------------------------------

def calibration_objective(
    parameters,
    category_sums,
    true_indices,
    regularization,
    adaptive=False
):

    scores = calibration_scores(
        category_sums,
        parameters,
        adaptive=adaptive
    )

    log_probabilities = (
        scores
        - logsumexp(
            scores,
            axis=1,
            keepdims=True
        )
    )

    n_samples = len(true_indices)

    cross_entropy = -np.mean(
        log_probabilities[
            np.arange(n_samples),
            true_indices
        ]
    )

    # Penalize departures from the original Mean method.
    reference = np.zeros_like(parameters)
    reference[0] = 1.0

    difference = parameters - reference

    penalty = (
        0.5
        * regularization
        * np.sum(difference ** 2)
    )

    loss = cross_entropy + penalty

    # Analytical gradient.
    residual = np.exp(log_probabilities)

    residual[
        np.arange(n_samples),
        true_indices
    ] -= 1

    residual /= n_samples

    gradient = np.zeros_like(parameters)

    gradient[0] = np.sum(
        residual * (-CAL_LOG_COUNTS[None, :])
    )

    gradient[1:1 + CAL_N_CLASSES] = (
        residual.sum(axis=0)
    )

    if adaptive:

        mapped_mass = np.clip(
            category_sums.sum(axis=1),
            0,
            1
        )

        uncertainty_proxy = 1 - mapped_mass

        gradient[1 + CAL_N_CLASSES:] = (
            residual
            * uncertainty_proxy[:, None]
        ).sum(axis=0)

    gradient += regularization * difference

    return float(loss), gradient


# ------------------------------------------------------------
# 5. NUMERICAL GRADIENT VALIDATION
# ------------------------------------------------------------

gradient_rng = np.random.default_rng(42)

synthetic_sums = gradient_rng.uniform(
    0.001,
    1,
    size=(32, 16)
)

synthetic_sums /= (
    synthetic_sums.sum(axis=1, keepdims=True)
    * 2
)

synthetic_labels = gradient_rng.integers(
    0,
    16,
    size=32
)

gradient_test_records = []

for adaptive in [False, True]:

    n_parameters = (
        1 + CAL_N_CLASSES
        + (CAL_N_CLASSES if adaptive else 0)
    )

    test_parameters = gradient_rng.normal(
        0,
        0.1,
        size=n_parameters
    )

    test_parameters[0] = 0.7

    _, analytical_gradient = calibration_objective(
        test_parameters,
        synthetic_sums,
        synthetic_labels,
        0.01,
        adaptive
    )

    numerical_gradient = np.zeros_like(
        test_parameters
    )

    step = 1e-6

    for index in range(n_parameters):

        positive = test_parameters.copy()
        negative = test_parameters.copy()

        positive[index] += step
        negative[index] -= step

        positive_loss, _ = calibration_objective(
            positive,
            synthetic_sums,
            synthetic_labels,
            0.01,
            adaptive
        )

        negative_loss, _ = calibration_objective(
            negative,
            synthetic_sums,
            synthetic_labels,
            0.01,
            adaptive
        )

        numerical_gradient[index] = (
            positive_loss - negative_loss
        ) / (2 * step)

    maximum_error = float(
        np.max(
            np.abs(
                analytical_gradient
                - numerical_gradient
            )
        )
    )

    gradient_test_records.append({
        "adaptive": adaptive,
        "parameters": n_parameters,
        "maximum_gradient_error": maximum_error,
        "passed": maximum_error < 1e-5
    })

calibration_gradient_test_df = pd.DataFrame(
    gradient_test_records
)

assert calibration_gradient_test_df["passed"].all()

print("\nGRADIENT VALIDATION")

display(calibration_gradient_test_df)

# ------------------------------------------------------------
# 6. EVALUATION FUNCTIONS
# ------------------------------------------------------------

def calibration_metrics(
    true_labels,
    predictions
):

    true_labels = np.asarray(true_labels)
    predictions = np.asarray(predictions)

    return {
        "accuracy": accuracy_score(
            true_labels,
            predictions
        ),

        "macro_f1": f1_score(
            true_labels,
            predictions,
            labels=CAL_CATEGORIES,
            average="macro",
            zero_division=0
        ),

        "false_clock": int(
            (
                (true_labels != "clock")
                & (predictions == "clock")
            ).sum()
        ),

        "false_knife": int(
            (
                (true_labels != "knife")
                & (predictions == "knife")
            ).sum()
        )
    }


def calibration_class_metrics(
    true_labels,
    predictions
):

    return pd.DataFrame({

        "category": CAL_CATEGORIES,

        "precision": precision_score(
            true_labels,
            predictions,
            labels=CAL_CATEGORIES,
            average=None,
            zero_division=0
        ),

        "recall": recall_score(
            true_labels,
            predictions,
            labels=CAL_CATEGORIES,
            average=None,
            zero_division=0
        ),

        "f1": f1_score(
            true_labels,
            predictions,
            labels=CAL_CATEGORIES,
            average=None,
            zero_division=0
        )
    })


def calibration_nll(scores, true_indices):

    return float(
        -np.mean(
            scores[
                np.arange(len(true_indices)),
                true_indices
            ]
            - logsumexp(scores, axis=1)
        )
    )


# ------------------------------------------------------------
# 7. TRAIN CALIBRATION PARAMETERS
# ------------------------------------------------------------

def fit_calibration(
    train_sums,
    train_indices,
    regularization,
    adaptive,
    seed
):

    rng = np.random.default_rng(seed)

    n_parameters = (
        1 + CAL_N_CLASSES
        + (CAL_N_CLASSES if adaptive else 0)
    )

    initial_parameters = rng.normal(
        0,
        0.05,
        size=n_parameters
    )

    initial_parameters[0] = rng.uniform(
        0.5,
        1.0
    )

    bounds = (
        [(0.0, 1.0)]
        + [(-3.0, 3.0)] * (n_parameters - 1)
    )

    loss_history = []

    def objective(parameters):

        return calibration_objective(
            parameters,
            train_sums,
            train_indices,
            regularization,
            adaptive
        )

    def callback(parameters):

        loss, _ = objective(parameters)

        loss_history.append(loss)

    initial_loss, _ = objective(
        initial_parameters
    )

    loss_history.append(initial_loss)

    result = minimize(
        objective,
        initial_parameters,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        callback=callback,
        options={
            "maxiter": 250,
            "ftol": 1e-10,
            "gtol": 1e-6
        }
    )

    assert np.isfinite(result.x).all()
    assert np.isfinite(result.fun)

    return result, loss_history


# ------------------------------------------------------------
# 8. FIVE-MODEL CALIBRATION EXPERIMENT
# ------------------------------------------------------------

for model_name in CAL_MODELS:

    print("\n" + "=" * 65)
    print("MODEL:", model_name)
    print("=" * 65)

    model_dir = AI_PREDICTION_DIR / model_name

    model_predictions = pd.read_parquet(
        model_dir / "predictions.parquet"
    )

    row_order = pd.read_csv(
        model_dir / "output_row_order.csv",
        dtype=str,
        keep_default_na=False
    )

    pd.testing.assert_frame_equal(

        model_predictions[
            IP_KEYS + ["split"]
        ].astype(str).reset_index(drop=True),

        row_order[
            IP_KEYS + ["split"]
        ].astype(str).reset_index(drop=True)
    )

    with np.load(
        model_dir / "model_outputs.npz"
    ) as outputs:

        probabilities = outputs["probabilities"]

    assert probabilities.shape == (7360, 1000)

    train_mask = model_predictions[
        "split"
    ].eq("train").to_numpy()

    val_mask = model_predictions[
        "split"
    ].isin(
        ["validation", "val"]
    ).to_numpy()

    test_mask = model_predictions[
        "split"
    ].eq("test").to_numpy()

    assert train_mask.sum() == 5160
    assert val_mask.sum() == 1104
    assert test_mask.sum() == 1096

    assert not (train_mask & val_mask).any()
    assert not (train_mask & test_mask).any()
    assert not (val_mask & test_mask).any()

    train_sources = set(
        model_predictions.loc[
            train_mask, "source_id"
        ]
    )

    val_sources = set(
        model_predictions.loc[
            val_mask, "source_id"
        ]
    )

    test_sources = set(
        model_predictions.loc[
            test_mask, "source_id"
        ]
    )

    assert train_sources.isdisjoint(val_sources)
    assert train_sources.isdisjoint(test_sources)
    assert val_sources.isdisjoint(test_sources)

    # Only train and validation probabilities are processed.
    train_sums = calibration_category_sums(
        probabilities[train_mask]
    )

    val_sums = calibration_category_sums(
        probabilities[val_mask]
    )

    del probabilities

    train_labels = model_predictions.loc[
        train_mask, "category"
    ].to_numpy()

    val_labels = model_predictions.loc[
        val_mask, "category"
    ].to_numpy()

    train_indices = np.array([
        CAL_CATEGORY_INDEX[label]
        for label in train_labels
    ])

    val_indices = np.array([
        CAL_CATEGORY_INDEX[label]
        for label in val_labels
    ])

    assert len(np.unique(train_indices)) == 16
    assert len(np.unique(val_indices)) == 16

    # --------------------------------------------------------
    # 9. ORIGINAL MEAN BASELINE
    # --------------------------------------------------------

    baseline_predictions = original_mean_predict(
        val_sums
    )

    np.testing.assert_array_equal(
        baseline_predictions,

        model_predictions.loc[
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

    # --------------------------------------------------------
    # 10. PREVIOUS BALANCED ALPHA METHOD
    # --------------------------------------------------------

    previous_alpha = float(
        selected_mapping_df.loc[
            selected_mapping_df["model"].eq(model_name),
            "selected_alpha"
        ].iloc[0]
    )

    previous_parameters = np.zeros(
        1 + CAL_N_CLASSES
    )

    previous_parameters[0] = previous_alpha

    previous_predictions = calibration_predict(
        val_sums,
        previous_parameters,
        adaptive=False
    )

    previous_metrics = calibration_metrics(
        val_labels,
        previous_predictions
    )

    previous_classes = calibration_class_metrics(
        val_labels,
        previous_predictions
    )

    # --------------------------------------------------------
    # 11. CANDIDATE OPTIMIZATION
    # --------------------------------------------------------

    model_candidates = []

    for method in CAL_METHODS:

        adaptive = (
            method == "Adaptive Calibration"
        )

        for regularization in CAL_REGULARIZATION:

            seed_parameters = []
            seed_metrics = []
            convergence_status = []

            for seed in CAL_SEEDS:

                result, loss_history = fit_calibration(
                    train_sums,
                    train_indices,
                    regularization,
                    adaptive,
                    seed
                )

                parameters = result.x.copy()

                predictions = calibration_predict(
                    val_sums,
                    parameters,
                    adaptive
                )

                metrics = calibration_metrics(
                    val_labels,
                    predictions
                )

                seed_parameters.append(parameters)
                seed_metrics.append(metrics)

                convergence_status.append(
                    bool(result.success)
                )

                calibration_run_records.append({
                    "model": model_name,
                    "method": method,
                    "regularization": regularization,
                    "seed": seed,
                    "converged": bool(result.success),
                    "iterations": int(result.nit),
                    "alpha": float(parameters[0]),
                    "training_objective": float(result.fun),

                    "validation_nll": calibration_nll(
                        calibration_scores(
                            val_sums,
                            parameters,
                            adaptive
                        ),
                        val_indices
                    ),

                    **metrics
                })

                for iteration, loss in enumerate(
                    loss_history
                ):

                    calibration_learning_records.append({
                        "model": model_name,
                        "method": method,
                        "regularization": regularization,
                        "seed": seed,
                        "iteration": iteration,
                        "training_objective": loss
                    })

            # Use the mean of three fitted parameter vectors.
            # No best-seed selection.

            averaged_parameters = np.mean(
                seed_parameters,
                axis=0
            )

            candidate_predictions = calibration_predict(
                val_sums,
                averaged_parameters,
                adaptive
            )

            candidate_metrics = calibration_metrics(
                val_labels,
                candidate_predictions
            )

            candidate_classes = calibration_class_metrics(
                val_labels,
                candidate_predictions
            )

            precision_changes = (
                candidate_classes["precision"]
                - baseline_classes["precision"]
            )

            recall_changes = (
                candidate_classes["recall"]
                - baseline_classes["recall"]
            )

            worst_precision_change = float(
                precision_changes.min()
            )

            worst_recall_change = float(
                recall_changes.min()
            )

            # Evaluate the actual averaged-parameter
            # candidate rather than only the seed averages.

            accepted = bool(

                all(convergence_status)

                and candidate_metrics["accuracy"]
                >= baseline_metrics["accuracy"]

                and candidate_metrics["macro_f1"]
                >= baseline_metrics["macro_f1"]

                and candidate_metrics["false_clock"]
                < baseline_metrics["false_clock"]

                and candidate_metrics["false_knife"]
                <= baseline_metrics["false_knife"]

                and worst_precision_change
                >= -CAL_MAX_CATEGORY_DROP - 1e-10

                and worst_recall_change
                >= -CAL_MAX_CATEGORY_DROP - 1e-10
            )

            candidate_record = {
                "model": model_name,
                "method": method,
                "regularization": regularization,
                "alpha": float(averaged_parameters[0]),

                **candidate_metrics,

                "accuracy_seed_mean": float(
                    np.mean([
                        m["accuracy"]
                        for m in seed_metrics
                    ])
                ),

                "accuracy_seed_std": float(
                    np.std([
                        m["accuracy"]
                        for m in seed_metrics
                    ], ddof=1)
                ),

                "macro_f1_seed_mean": float(
                    np.mean([
                        m["macro_f1"]
                        for m in seed_metrics
                    ])
                ),

                "macro_f1_seed_std": float(
                    np.std([
                        m["macro_f1"]
                        for m in seed_metrics
                    ], ddof=1)
                ),

                "worst_precision_change_pp":
                    worst_precision_change * 100,

                "worst_recall_change_pp":
                    worst_recall_change * 100,

                "all_seeds_converged":
                    all(convergence_status),

                "accepted": accepted
            }

            calibration_candidate_records.append(
                candidate_record
            )

            model_candidates.append({
                **candidate_record,
                "parameters": averaged_parameters,
                "predictions": candidate_predictions,
                "class_metrics": candidate_classes,
                "adaptive": adaptive
            })

            print(
                method,
                "| lambda:", regularization,
                "| accuracy:",
                round(
                    candidate_metrics["accuracy"] * 100,
                    2
                ),
                "| false clock:",
                candidate_metrics["false_clock"],
                "| accepted:", accepted
            )

    # --------------------------------------------------------
    # 12. VALIDATION-BASED SELECTION
    # --------------------------------------------------------

    accepted_candidates = [
        candidate
        for candidate in model_candidates
        if candidate["accepted"]
    ]

    if accepted_candidates:

        selected = sorted(
            accepted_candidates,

            key=lambda candidate: (
                -candidate["macro_f1"],
                -candidate["accuracy"],
                candidate["false_clock"],
                candidate["adaptive"],
                -candidate["regularization"]
            )
        )[0]

        final_method = selected["method"]

        final_parameters = selected[
            "parameters"
        ].copy()

        final_predictions = selected[
            "predictions"
        ].copy()

        final_adaptive = selected["adaptive"]

        final_regularization = selected[
            "regularization"
        ]

        selection_status = "Calibration accepted"

    else:

        final_method = "Original Mean"

        final_parameters = np.zeros(
            1 + CAL_N_CLASSES
        )

        final_parameters[0] = 1.0

        final_predictions = baseline_predictions.copy()

        final_adaptive = False
        final_regularization = None

        selection_status = "Baseline retained"

    final_metrics = calibration_metrics(
        val_labels,
        final_predictions
    )

    final_classes = calibration_class_metrics(
        val_labels,
        final_predictions
    )

    # --------------------------------------------------------
    # 13. STORE SELECTED METHOD
    # --------------------------------------------------------

    calibration_selected_records.append({

        "model": model_name,
        "selected_method": final_method,
        "status": selection_status,
        "alpha": float(final_parameters[0]),
        "regularization": final_regularization,

        "baseline_accuracy":
            baseline_metrics["accuracy"],

        "balanced_alpha_accuracy":
            previous_metrics["accuracy"],

        "selected_accuracy":
            final_metrics["accuracy"],

        "baseline_macro_f1":
            baseline_metrics["macro_f1"],

        "balanced_alpha_macro_f1":
            previous_metrics["macro_f1"],

        "selected_macro_f1":
            final_metrics["macro_f1"],

        "baseline_false_clock":
            baseline_metrics["false_clock"],

        "balanced_alpha_false_clock":
            previous_metrics["false_clock"],

        "selected_false_clock":
            final_metrics["false_clock"],

        "baseline_false_knife":
            baseline_metrics["false_knife"],

        "balanced_alpha_false_knife":
            previous_metrics["false_knife"],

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

    # --------------------------------------------------------
    # 14. SAVE CATEGORY PARAMETERS
    # --------------------------------------------------------

    parameter_config = {

        "model": model_name,
        "method": final_method,
        "adaptive": final_adaptive,
        "regularization": final_regularization,
        "categories": CAL_CATEGORIES,
        "subclass_counts": CAL_SUBCLASS_COUNTS.tolist(),
        "parameters": final_parameters.tolist(),
        "seeds": CAL_SEEDS,
        "epsilon": CAL_EPS,
        "selection_split": "validation",
        "test_evaluated": False
    }

    with open(
        CALIBRATION_PARAMETER_DIR
        / f"{model_name}.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            parameter_config,
            file,
            indent=2,
            ensure_ascii=False
        )

    for index, category in enumerate(
        CAL_CATEGORIES
    ):

        calibration_parameter_records.append({

            "model": model_name,
            "category": category,

            "category_bias": float(
                final_parameters[1 + index]
            ),

            "adaptive_weight": float(
                final_parameters[
                    1 + CAL_N_CLASSES + index
                ]
            ) if final_adaptive else 0.0
        })

    # --------------------------------------------------------
    # 15. CATEGORY-LEVEL COMPARISON
    # --------------------------------------------------------

    for method, class_frame in [

        ("Original Mean", baseline_classes),

        ("Balanced Alpha", previous_classes),

        ("Selected Calibration", final_classes)
    ]:

        class_frame = class_frame.copy()

        class_frame["model"] = model_name
        class_frame["method"] = method

        class_frame["precision_change_pp"] = (
            class_frame["precision"]
            - baseline_classes["precision"]
        ) * 100

        class_frame["recall_change_pp"] = (
            class_frame["recall"]
            - baseline_classes["recall"]
        ) * 100

        class_frame["f1_change_pp"] = (
            class_frame["f1"]
            - baseline_classes["f1"]
        ) * 100

        calibration_category_parts.append(
            class_frame
        )

    # --------------------------------------------------------
    # 16. IMAGE-LEVEL VALIDATION COMPARISON
    # --------------------------------------------------------

    comparison = model_predictions.loc[
        val_mask,
        IP_KEYS + ["split"]
    ].copy()

    comparison["model"] = model_name

    comparison["baseline_prediction"] = (
        baseline_predictions
    )

    comparison["balanced_alpha_prediction"] = (
        previous_predictions
    )

    comparison["calibrated_prediction"] = (
        final_predictions
    )

    comparison["baseline_correct"] = (
        baseline_predictions == val_labels
    )

    comparison["calibrated_correct"] = (
        final_predictions == val_labels
    )

    comparison["error_corrected"] = (
        ~comparison["baseline_correct"]
        & comparison["calibrated_correct"]
    )

    comparison["new_error_created"] = (
        comparison["baseline_correct"]
        & ~comparison["calibrated_correct"]
    )

    calibration_prediction_parts.append(
        comparison
    )

    print("\nSELECTED METHOD:", final_method)
    print("Status:", selection_status)

    print(
        "Accuracy:",
        round(
            baseline_metrics["accuracy"] * 100,
            3
        ),
        "->",
        round(
            final_metrics["accuracy"] * 100,
            3
        )
    )

    print(
        "False clock:",
        baseline_metrics["false_clock"],
        "->",
        final_metrics["false_clock"]
    )

# ------------------------------------------------------------
# 17. COMBINE EXPERIMENT RESULTS
# ------------------------------------------------------------

calibration_runs_df = pd.DataFrame(
    calibration_run_records
)

calibration_candidates_df = pd.DataFrame(
    calibration_candidate_records
)

calibration_selected_df = pd.DataFrame(
    calibration_selected_records
)

calibration_class_df = pd.concat(
    calibration_category_parts,
    ignore_index=True
)

calibration_validation_df = pd.concat(
    calibration_prediction_parts,
    ignore_index=True
)

calibration_parameters_df = pd.DataFrame(
    calibration_parameter_records
)

calibration_learning_df = pd.DataFrame(
    calibration_learning_records
)

calibration_selected_df["accuracy_change_pp"] = (
    calibration_selected_df["selected_accuracy"]
    - calibration_selected_df["baseline_accuracy"]
) * 100

calibration_selected_df["macro_f1_change_pp"] = (
    calibration_selected_df["selected_macro_f1"]
    - calibration_selected_df["baseline_macro_f1"]
) * 100

calibration_selected_df["false_clock_reduction"] = (
    calibration_selected_df["baseline_false_clock"]
    - calibration_selected_df["selected_false_clock"]
)

calibration_selected_df["false_knife_reduction"] = (
    calibration_selected_df["baseline_false_knife"]
    - calibration_selected_df["selected_false_knife"]
)

calibration_error_changes_df = (
    calibration_validation_df.groupby("model")
    .agg(
        corrected_errors=("error_corrected", "sum"),
        new_errors=("new_error_created", "sum")
    )
    .reset_index()
)

calibration_error_changes_df["net_corrected_errors"] = (
    calibration_error_changes_df["corrected_errors"]
    - calibration_error_changes_df["new_errors"]
)

# ------------------------------------------------------------
# 18. THREE-SEED STABILITY
# ------------------------------------------------------------

calibration_stability_df = (
    calibration_runs_df.groupby([
        "model",
        "method",
        "regularization"
    ])
    .agg(
        runs=("seed", "size"),
        converged_runs=("converged", "sum"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        alpha_mean=("alpha", "mean"),
        alpha_std=("alpha", "std")
    )
    .reset_index()
)

assert calibration_stability_df["runs"].eq(3).all()

# ------------------------------------------------------------
# 19. DISPLAY RESULTS
# ------------------------------------------------------------

print("\nCALIBRATION CANDIDATES")

display(
    calibration_candidates_df.round(5)
)

print("\nSELECTED CALIBRATION RESULTS")

display(
    calibration_selected_df.round(5)
)

print("\nTHREE-SEED STABILITY")

display(
    calibration_stability_df.round(6)
)

print("\nCORRECTED AND NEWLY CREATED ERRORS")

display(calibration_error_changes_df)

print("\nCLOCK, KNIFE, DOG AND BIRD METRICS")

display(
    calibration_class_df.loc[
        calibration_class_df["category"].isin([
            "clock", "knife", "dog", "bird"
        ])
    ].round(4)
)

print("\nWORST CATEGORY PERFORMANCE CHANGES")

display(
    calibration_class_df.loc[
        calibration_class_df["method"].eq(
            "Selected Calibration"
        )
    ]
    .sort_values("precision_change_pp")
    .head(15)
    .round(4)
)

# ------------------------------------------------------------
# 20. FIGURE SAVE FUNCTION
# ------------------------------------------------------------

calibration_saved_figures = []

def save_calibration_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "svg"]:

        fig.savefig(
            CALIBRATION_FIGURE_DIR
            / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

    calibration_saved_figures.append(name)

    plt.show()
    plt.close(fig)


# ------------------------------------------------------------
# 21. ACCURACY COMPARISON
# ------------------------------------------------------------

accuracy_plot = calibration_selected_df.melt(

    id_vars="model",

    value_vars=[
        "baseline_accuracy",
        "balanced_alpha_accuracy",
        "selected_accuracy"
    ],

    var_name="method",
    value_name="accuracy"
)

accuracy_plot["accuracy_pct"] = (
    accuracy_plot["accuracy"] * 100
)

accuracy_plot["method"] = accuracy_plot[
    "method"
].map({
    "baseline_accuracy": "Original Mean",
    "balanced_alpha_accuracy": "Balanced Alpha",
    "selected_accuracy": "Selected Calibration"
})

fig, ax = plt.subplots(figsize=(13, 6))

sns.barplot(
    data=accuracy_plot,
    x="model",
    y="accuracy_pct",
    hue="method",
    errorbar=None,
    ax=ax
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.1f",
        fontsize=8
    )

ax.set_ylim(0, 100)
ax.set_title("Validation Accuracy Comparison")
ax.set_ylabel("Accuracy (%)")

save_calibration_figure(
    fig,
    "001_calibration_accuracy_comparison"
)

# ------------------------------------------------------------
# 22. FALSE CLOCK COMPARISON
# ------------------------------------------------------------

clock_plot = calibration_selected_df.melt(

    id_vars="model",

    value_vars=[
        "baseline_false_clock",
        "balanced_alpha_false_clock",
        "selected_false_clock"
    ],

    var_name="method",
    value_name="false_clock"
)

clock_plot["method"] = clock_plot["method"].map({
    "baseline_false_clock": "Original Mean",
    "balanced_alpha_false_clock": "Balanced Alpha",
    "selected_false_clock": "Selected Calibration"
})

fig, ax = plt.subplots(figsize=(13, 6))

sns.barplot(
    data=clock_plot,
    x="model",
    y="false_clock",
    hue="method",
    errorbar=None,
    ax=ax
)

for container in ax.containers:
    ax.bar_label(container, fmt="%d")

ax.set_title("False Clock Prediction Comparison")
ax.set_ylabel("False clock predictions")

save_calibration_figure(
    fig,
    "002_false_clock_comparison"
)

# ------------------------------------------------------------
# 23. CATEGORY PRECISION AND RECALL CHANGES
# ------------------------------------------------------------

selected_class_frame = calibration_class_df.loc[
    calibration_class_df["method"].eq(
        "Selected Calibration"
    )
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(18, 9)
)

for ax, metric, title in [

    (
        axes[0],
        "precision_change_pp",
        "Precision Change"
    ),

    (
        axes[1],
        "recall_change_pp",
        "Recall Change"
    )
]:

    matrix = selected_class_frame.pivot(
        index="category",
        columns="model",
        values=metric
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
        linewidths=0.5,
        cbar_kws={
            "label": "Percentage points"
        },
        ax=ax
    )

    ax.set_title(title)

save_calibration_figure(
    fig,
    "003_category_performance_changes"
)

# ------------------------------------------------------------
# 24. REGULARIZATION SENSITIVITY
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(13, 7))

sns.lineplot(
    data=calibration_candidates_df,
    x="regularization",
    y="macro_f1",
    hue="model",
    style="method",
    markers=True,
    dashes=True,
    ax=ax
)

ax.set_xscale("log")
ax.set_title("Regularization Sensitivity")
ax.set_xlabel("L2 regularization strength")
ax.set_ylabel("Validation Macro F1")
ax.grid(alpha=0.2)

save_calibration_figure(
    fig,
    "004_regularization_sensitivity"
)

# ------------------------------------------------------------
# 25. OPTIMIZATION CONVERGENCE
# ------------------------------------------------------------

learning_plot = calibration_learning_df.loc[
    calibration_learning_df["regularization"].eq(0.01)
    & calibration_learning_df["seed"].eq(42)
]

fig, ax = plt.subplots(figsize=(13, 7))

sns.lineplot(
    data=learning_plot,
    x="iteration",
    y="training_objective",
    hue="model",
    style="method",
    ax=ax
)

ax.set_title(
    "Optimization Convergence (lambda=0.01, seed=42)"
)

ax.set_xlabel("Optimizer iteration")
ax.set_ylabel("Regularized training objective")
ax.grid(alpha=0.2)

save_calibration_figure(
    fig,
    "005_optimization_convergence"
)

# ------------------------------------------------------------
# 26. LEARNED CATEGORY CORRECTIONS
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(18, 9)
)

for ax, metric, title in [

    (
        axes[0],
        "category_bias",
        "Learned Category Bias"
    ),

    (
        axes[1],
        "adaptive_weight",
        "Adaptive Category Weight"
    )
]:

    matrix = calibration_parameters_df.pivot(
        index="category",
        columns="model",
        values=metric
    ).reindex(
        index=CAL_CATEGORIES,
        columns=CAL_MODELS
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu",
        center=0,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(title)

save_calibration_figure(
    fig,
    "006_learned_category_corrections"
)

# ------------------------------------------------------------
# 27. SAVE ALL EXPERIMENT OUTPUTS
# ------------------------------------------------------------

calibration_tables = {

    "001_gradient_validation":
        calibration_gradient_test_df,

    "002_individual_seed_runs":
        calibration_runs_df,

    "003_calibration_candidates":
        calibration_candidates_df,

    "004_selected_calibration":
        calibration_selected_df,

    "005_category_metrics":
        calibration_class_df,

    "006_three_seed_stability":
        calibration_stability_df,

    "007_error_changes":
        calibration_error_changes_df,

    "008_learned_parameters":
        calibration_parameters_df,

    "009_optimization_history":
        calibration_learning_df
}

for name, table in calibration_tables.items():

    table.to_csv(
        CALIBRATION_TABLE_DIR / f"{name}.csv",
        index=False
    )

calibration_validation_df.to_parquet(
    CALIBRATION_TABLE_DIR
    / "validation_predictions.parquet",
    index=False
)

# ------------------------------------------------------------
# 28. FINAL INTEGRITY CHECKS
# ------------------------------------------------------------

expected_runs = (
    len(CAL_MODELS)
    * len(CAL_METHODS)
    * len(CAL_REGULARIZATION)
    * len(CAL_SEEDS)
)

assert len(calibration_runs_df) == expected_runs

assert len(calibration_candidates_df) == 40
assert len(calibration_selected_df) == 5
assert len(calibration_class_df) == 240
assert len(calibration_validation_df) == 5520

assert not calibration_validation_df[
    "split"
].eq("test").any()

assert (
    calibration_selected_df["accuracy_change_pp"]
    >= -1e-10
).all()

assert (
    calibration_selected_df["macro_f1_change_pp"]
    >= -1e-10
).all()

assert (
    calibration_selected_df["false_clock_reduction"]
    >= 0
).all()

assert (
    calibration_selected_df["false_knife_reduction"]
    >= 0
).all()

assert (
    calibration_selected_df[
        "worst_precision_change_pp"
    ] >= -5.000001
).all()

assert (
    calibration_selected_df[
        "worst_recall_change_pp"
    ] >= -5.000001
).all()

assert len(calibration_saved_figures) == 6

# ------------------------------------------------------------
# 29. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("ADAPTIVE CATEGORY CALIBRATION SUMMARY")
print("=" * 65)

print("Models preserved:", len(CAL_MODELS))
print("Object categories:", CAL_N_CLASSES)

print(
    "Gradient tests:",
    calibration_gradient_test_df["passed"].sum(),
    "/",
    len(calibration_gradient_test_df)
)

print("Optimization runs:", len(calibration_runs_df))

print(
    "Converged runs:",
    calibration_runs_df["converged"].sum(),
    "/",
    len(calibration_runs_df)
)

print(
    "Candidate configurations:",
    len(calibration_candidates_df)
)

print(
    "Accepted configurations:",
    calibration_candidates_df["accepted"].sum()
)

print(
    "Models with accepted calibration:",
    calibration_selected_df["status"]
    .eq("Calibration accepted").sum()
)

print(
    "Models retaining original Mean:",
    calibration_selected_df["status"]
    .eq("Baseline retained").sum()
)

print(
    "False clock reduction:",
    calibration_selected_df[
        "false_clock_reduction"
    ].sum()
)

print(
    "False knife reduction:",
    calibration_selected_df[
        "false_knife_reduction"
    ].sum()
)

print(
    "Corrected errors:",
    calibration_error_changes_df[
        "corrected_errors"
    ].sum()
)

print(
    "New errors:",
    calibration_error_changes_df[
        "new_errors"
    ].sum()
)

print("Maximum allowed category loss: 5 pp")
print("Validation predictions:", 5520)
print("Saved tables:", len(calibration_tables))
print("Saved figures:", len(calibration_saved_figures))
print("Saved parameter configurations:", 5)

print("Test predictions evaluated: 0")
print("Test images used for optimization: 0")
print("Additional GPU inference: 0")
print("Original predictions modified: 0")
print("Original features modified: 0")

print(
    "Elapsed seconds:",
    round(
        time.perf_counter() - calibration_start,
        2
    )
)

print("\nADAPTIVE CALIBRATION COMPLETED")
