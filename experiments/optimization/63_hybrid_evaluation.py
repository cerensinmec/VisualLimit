# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 325
# ============================================================
# HYBRID METHOD AND FINAL TEST EVALUATION
# ============================================================

import time
import gc
import json
import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

final_start = time.perf_counter()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

FINAL_DIR = PROJECT_DIR / "final_evaluation"
FINAL_DIR.mkdir(parents=True, exist_ok=True)

FINAL_PARAMETER_DIR = FINAL_DIR / "parameters"
FINAL_PARAMETER_DIR.mkdir(exist_ok=True)

FINAL_MODELS = list(ASO_MODELS)
FINAL_CATEGORIES = np.asarray(AI_CATEGORY_ORDER)

FINAL_METHODS = [
    "Baseline",
    "Category",
    "Fixed Spectral",
    "Adaptive Spectral",
    "Hybrid"
]

FINAL_BATCH_SIZE = 32

# ------------------------------------------------------------
# 2. Freeze category optimization configurations
# ------------------------------------------------------------

final_category_configs = {}
final_mapping_parameters = {}

for model_name in FINAL_MODELS:

    candidates = ba_candidates_df.loc[
        ba_candidates_df["model"].eq(model_name)
        & ba_candidates_df["convergence_pass"].eq(True)
    ].copy()

    candidate = candidates.sort_values(
        [
            "macro_f1",
            "accuracy",
            "false_clock",
            "config_id"
        ],
        ascending=[False, False, True, True]
    ).iloc[0]

    config_id = int(candidate["config_id"])

    config = {
        "lambda": float(candidate["lambda"]),
        "beta": float(candidate["beta"]),
        "gamma": float(candidate["gamma"])
    }

    assert config == BA_CONFIGS[config_id - 1]

    final_category_configs[model_name] = {
        "config_id": config_id,
        **config,
        "validation_accuracy": float(
            candidate["accuracy"]
        ),
        "validation_macro_f1": float(
            candidate["macro_f1"]
        ),
        "accepted_original_criteria": bool(
            candidate["accepted"]
        )
    }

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

    train_mask = model_predictions[
        "split"
    ].eq("train").to_numpy()

    val_mask = model_predictions[
        "split"
    ].isin(["val", "validation"]).to_numpy()

    assert train_mask.sum() == 5160
    assert val_mask.sum() == 1104

    with np.load(
        model_dir / "model_outputs.npz"
    ) as outputs:

        train_probs = outputs[
            "probabilities"
        ][train_mask]

        val_probs = outputs[
            "probabilities"
        ][val_mask]

    train_sums = calibration_category_sums(
        train_probs
    )

    val_sums = calibration_category_sums(
        val_probs
    )

    train_indices = np.array([
        CAL_CATEGORY_INDEX[label]
        for label in model_predictions.loc[
            train_mask, "category"
        ]
    ])

    val_labels = model_predictions.loc[
        val_mask, "category"
    ].to_numpy()

    train_data = ba_prepare_training(
        train_sums,
        train_indices
    )

    parameter_list = []

    for seed in BA_SEEDS:

        result, history = ba_fit(
            train_data,
            config,
            seed
        )

        assert result.success

        parameter_list.append(
            result.x.copy()
        )

    parameters = np.mean(
        parameter_list,
        axis=0
    )

    # Verify that the recovered parameters reproduce
    # the previously recorded validation performance.

    recovered_predictions = calibration_predict(
        val_sums,
        parameters,
        adaptive=True
    )

    recovered_metrics = calibration_metrics(
        val_labels,
        recovered_predictions
    )

    np.testing.assert_allclose(
        recovered_metrics["accuracy"],
        candidate["accuracy"],
        atol=1e-10
    )

    np.testing.assert_allclose(
        recovered_metrics["macro_f1"],
        candidate["macro_f1"],
        atol=1e-10
    )

    final_mapping_parameters[
        model_name
    ] = parameters

    np.savez(
        FINAL_PARAMETER_DIR
        / f"{model_name}_category.npz",

        parameters=parameters,
        config_id=config_id,
        seeds=np.asarray(BA_SEEDS)
    )

    print(
        model_name,
        "| Category config:", config_id,
        "| Validation reproduced: PASSED"
    )

# ------------------------------------------------------------
# 3. Freeze spectral configurations
# ------------------------------------------------------------

final_spectral_configs = {}
final_selectors = {}

for model_name in FINAL_MODELS:

    with open(
        ASO_MODEL_DIR / f"{model_name}.json",
        encoding="utf-8"
    ) as file:

        configuration = json.load(file)

    assert configuration[
        "selection_split"
    ] == "validation"

    assert configuration[
        "filter_order"
    ] == ASO_FILTER_NAMES

    assert configuration[
        "filters"
    ] == ASO_FILTERS

    assert configuration[
        "feature_names"
    ] == ASO_FEATURE_NAMES

    final_spectral_configs[
        model_name
    ] = configuration

    final_selectors[model_name] = joblib.load(
        ASO_MODEL_DIR / f"{model_name}.joblib"
    )

    assert len(
        final_selectors[model_name]
    ) == 3

# Save configurations before test evaluation.

with open(
    FINAL_DIR / "frozen_experiment_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        {
            "category": final_category_configs,
            "spectral": final_spectral_configs,
            "methods": FINAL_METHODS,
            "selection_split": "validation",
            "category_experiment": "exploratory",
            "hybrid_policy": "adaptive_plus_category"
        },
        file,
        indent=2
    )

print("\nFrozen configurations saved.")

# ------------------------------------------------------------
# 4. Prepare test data
# ------------------------------------------------------------

final_test_df = (
    ai_inference_df.loc[
        ai_inference_df["split"].eq("test")
    ]
    .sort_values(IP_KEYS)
    .reset_index(drop=True)
    .copy()
)

assert len(final_test_df) == 1096

assert final_test_df[
    "source_id"
].nunique() == 1050

assert not final_test_df.duplicated(
    IP_KEYS
).any()

development_sources = set(
    ai_inference_df.loc[
        ai_inference_df["split"].ne("test"),
        "source_id"
    ]
)

assert development_sources.isdisjoint(
    set(final_test_df["source_id"])
)

final_labels = final_test_df[
    "category"
].to_numpy()

final_n = len(final_test_df)

# ------------------------------------------------------------
# 5. Extract compact features and prepare required filters
# ------------------------------------------------------------

final_rgb_images = []
final_feature_records = []

for path in final_test_df["local_image_path"]:

    with Image.open(path) as image:

        rgb = np.asarray(
            image.convert("RGB")
        ).copy()

    final_rgb_images.append(rgb)

    final_feature_records.append(
        aso_extract_features(rgb)
    )

final_X = np.vstack(
    final_feature_records
)

assert final_X.shape == (
    final_n,
    len(ASO_FEATURE_NAMES)
)

assert np.isfinite(final_X).all()

final_adaptive_indices = {}
final_fixed_indices = {}

for model_name in FINAL_MODELS:

    utilities = np.mean(
        [
            selector.predict(final_X)
            for selector in final_selectors[
                model_name
            ]
        ],
        axis=0
    )

    final_adaptive_indices[
        model_name
    ] = np.argmax(
        utilities,
        axis=1
    )

    final_fixed_indices[
        model_name
    ] = ASO_FILTER_NAMES.index(
        final_spectral_configs[
            model_name
        ]["best_fixed_filter"]
    )

# Prepare only filters required by frozen policies.

required_filters = set()

for model_name in FINAL_MODELS:

    fixed_index = final_fixed_indices[
        model_name
    ]

    for image_index, adaptive_index in enumerate(
        final_adaptive_indices[model_name]
    ):

        for filter_index in [
            fixed_index,
            adaptive_index
        ]:

            if filter_index != 0:

                required_filters.add(
                    (
                        image_index,
                        int(filter_index)
                    )
                )

final_filtered_images = {}
final_clipping_records = []

for image_index, rgb in enumerate(
    final_rgb_images
):

    needed = sorted({
        filter_index
        for i, filter_index in required_filters
        if i == image_index
    })

    if not needed:
        continue

    spectrum, band_indices = aso_fourier(rgb)

    for filter_index in needed:

        filter_name = ASO_FILTER_NAMES[
            filter_index
        ]

        filtered, clipping_rate = aso_apply_filter(
            spectrum,
            band_indices,
            ASO_FILTERS[filter_name]
        )

        final_filtered_images[
            (image_index, filter_index)
        ] = Image.fromarray(filtered)

        final_clipping_records.append({
            "image_index": image_index,
            "filter": filter_name,
            "clipping_rate": clipping_rate
        })

print("\nTest images:", final_n)
print(
    "Unique filtered images:",
    len(final_filtered_images)
)

# ------------------------------------------------------------
# 6. Metrics
# ------------------------------------------------------------

def final_metrics(labels, predictions):

    labels = np.asarray(labels)
    predictions = np.asarray(predictions)

    return {

        "accuracy": accuracy_score(
            labels, predictions
        ),

        "macro_precision": precision_score(
            labels,
            predictions,
            labels=FINAL_CATEGORIES,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            labels,
            predictions,
            labels=FINAL_CATEGORIES,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            labels,
            predictions,
            labels=FINAL_CATEGORIES,
            average="macro",
            zero_division=0
        ),

        "false_clock": int(
            (
                (labels != "clock")
                & (predictions == "clock")
            ).sum()
        ),

        "false_knife": int(
            (
                (labels != "knife")
                & (predictions == "knife")
            ).sum()
        )
    }

# ------------------------------------------------------------
# 7. Five-model test inference
# ------------------------------------------------------------

final_prediction_parts = []
final_metric_records = []
final_new_predictions = 0

for model_name in FINAL_MODELS:

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    model_dir = AI_PREDICTION_DIR / model_name

    original_df = pd.read_parquet(
        model_dir / "predictions.parquet"
    )

    original_df["_probability_index"] = np.arange(
        len(original_df)
    )

    aligned = final_test_df[
        IP_KEYS + ["split", "image_sha256"]
    ].merge(
        original_df[
            IP_KEYS + [
                "split",
                "image_sha256",
                "_probability_index",
                "predicted_category"
            ]
        ],
        on=IP_KEYS + ["split", "image_sha256"],
        how="left",
        validate="one_to_one"
    )

    assert aligned[
        "_probability_index"
    ].notna().all()

    with np.load(
        model_dir / "model_outputs.npz"
    ) as outputs:

        original_probs = outputs[
            "probabilities"
        ][
            aligned[
                "_probability_index"
            ].astype(int).to_numpy()
        ]

    baseline_predictions = aso_predict_categories(
        original_probs
    )

    np.testing.assert_array_equal(
        baseline_predictions,
        aligned["predicted_category"].to_numpy()
    )

    parameters = final_mapping_parameters[
        model_name
    ]

    category_predictions = calibration_predict(
        calibration_category_sums(
            original_probs
        ),
        parameters,
        adaptive=True
    )

    fixed_indices = np.full(
        final_n,
        final_fixed_indices[model_name],
        dtype=int
    )

    adaptive_indices = final_adaptive_indices[
        model_name
    ]

    # Compute each required image/filter pair only once.

    required_pairs = sorted({
        (image_index, int(filter_index))
        for indices in [
            fixed_indices,
            adaptive_indices
        ]
        for image_index, filter_index in enumerate(
            indices
        )
        if filter_index != 0
    })

    probability_cache = {}

    if required_pairs:

        config = AI_MODEL_CONFIGS[
            model_name
        ]

        model = config["builder"](
            weights=config["weights"]
        ).to(AI_DEVICE).float().eval()

        model.requires_grad_(False)

        transform = config[
            "weights"
        ].transforms()

        for start in range(
            0,
            len(required_pairs),
            FINAL_BATCH_SIZE
        ):

            pairs = required_pairs[
                start:start + FINAL_BATCH_SIZE
            ]

            batch = torch.stack([
                transform(
                    final_filtered_images[pair]
                )
                for pair in pairs
            ]).to(AI_DEVICE)

            with torch.inference_mode():

                probabilities = torch.softmax(
                    model(batch),
                    dim=1
                ).cpu().numpy()

            assert np.isfinite(
                probabilities
            ).all()

            np.testing.assert_allclose(
                probabilities.sum(axis=1),
                1,
                atol=1e-6
            )

            for pair, probability in zip(
                pairs,
                probabilities
            ):

                probability_cache[pair] = (
                    probability.copy()
                )

            final_new_predictions += len(pairs)

        del model
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Reconstruct probability matrices for each policy.

    def get_policy_probabilities(indices):

        return np.stack([
            original_probs[image_index]
            if filter_index == 0
            else probability_cache[
                (
                    image_index,
                    int(filter_index)
                )
            ]
            for image_index, filter_index in enumerate(
                indices
            )
        ])

    fixed_probs = get_policy_probabilities(
        fixed_indices
    )

    adaptive_probs = get_policy_probabilities(
        adaptive_indices
    )

    fixed_predictions = aso_predict_categories(
        fixed_probs
    )

    adaptive_predictions = aso_predict_categories(
        adaptive_probs
    )

    hybrid_predictions = calibration_predict(
        calibration_category_sums(
            adaptive_probs
        ),
        parameters,
        adaptive=True
    )

    method_predictions = {

        "Baseline": baseline_predictions,

        "Category": category_predictions,

        "Fixed Spectral": fixed_predictions,

        "Adaptive Spectral": adaptive_predictions,

        "Hybrid": hybrid_predictions
    }

    method_filter_indices = {

        "Baseline": np.zeros(final_n, dtype=int),

        "Category": np.zeros(final_n, dtype=int),

        "Fixed Spectral": fixed_indices,

        "Adaptive Spectral": adaptive_indices,

        "Hybrid": adaptive_indices
    }

    # --------------------------------------------------------
    # 8. Paired prediction records
    # --------------------------------------------------------

    for method_name, predictions in (
        method_predictions.items()
    ):

        metrics = final_metrics(
            final_labels,
            predictions
        )

        final_metric_records.append({
            "model": model_name,
            "method": method_name,
            "images": final_n,
            **metrics
        })

        part = final_test_df[
            IP_KEYS + ["split"]
        ].copy()

        part["model"] = model_name
        part["method"] = method_name

        part["selected_filter"] = np.asarray(
            ASO_FILTER_NAMES
        )[
            method_filter_indices[method_name]
        ]

        part["predicted_category"] = predictions

        part["correct"] = (
            predictions == final_labels
        )

        part["false_clock"] = (
            (final_labels != "clock")
            & (predictions == "clock")
        )

        part["false_knife"] = (
            (final_labels != "knife")
            & (predictions == "knife")
        )

        part["baseline_correct"] = (
            baseline_predictions == final_labels
        )

        part["error_corrected"] = (
            ~part["baseline_correct"]
            & part["correct"]
        )

        part["new_error_created"] = (
            part["baseline_correct"]
            & ~part["correct"]
        )

        final_prediction_parts.append(part)

        print(
            method_name,
            "| Accuracy:",
            round(metrics["accuracy"] * 100, 2),
            "| Macro F1:",
            round(metrics["macro_f1"], 4)
        )

    del probability_cache
    del fixed_probs
    del adaptive_probs

    gc.collect()

# ------------------------------------------------------------
# 9. Overall performance comparison
# ------------------------------------------------------------

final_summary_df = pd.DataFrame(
    final_metric_records
)

final_predictions_df = pd.concat(
    final_prediction_parts,
    ignore_index=True
)

final_baseline = final_summary_df.loc[
    final_summary_df["method"].eq("Baseline")
].set_index("model")

for metric in ["accuracy", "macro_f1"]:

    final_summary_df[
        f"{metric}_change_pp"
    ] = (
        final_summary_df[metric]
        - final_summary_df["model"].map(
            final_baseline[metric]
        )
    ) * 100

for target in ["clock", "knife"]:

    column = f"false_{target}"

    final_summary_df[
        f"{column}_reduction"
    ] = (
        final_summary_df["model"].map(
            final_baseline[column]
        )
        - final_summary_df[column]
    )

# ------------------------------------------------------------
# 10. Dataset-level comparison
# ------------------------------------------------------------

final_dataset_df = (
    final_predictions_df.groupby([
        "model",
        "method",
        "dataset"
    ])
    .agg(
        images=("correct", "size"),
        accuracy=("correct", "mean"),
        false_clock=("false_clock", "sum"),
        false_knife=("false_knife", "sum")
    )
    .reset_index()
)

# ------------------------------------------------------------
# 11. Category-level performance
# ------------------------------------------------------------

final_class_records = []

for (model_name, method_name), group in (
    final_predictions_df.groupby([
        "model",
        "method"
    ])
):

    precision = precision_score(
        group["category"],
        group["predicted_category"],
        labels=FINAL_CATEGORIES,
        average=None,
        zero_division=0
    )

    recall = recall_score(
        group["category"],
        group["predicted_category"],
        labels=FINAL_CATEGORIES,
        average=None,
        zero_division=0
    )

    f1 = f1_score(
        group["category"],
        group["predicted_category"],
        labels=FINAL_CATEGORIES,
        average=None,
        zero_division=0
    )

    for index, category in enumerate(
        FINAL_CATEGORIES
    ):

        final_class_records.append({
            "model": model_name,
            "method": method_name,
            "category": category,
            "precision": precision[index],
            "recall": recall[index],
            "f1": f1[index]
        })

final_class_df = pd.DataFrame(
    final_class_records
)

# ------------------------------------------------------------
# 12. Error correction and newly introduced errors
# ------------------------------------------------------------

final_error_changes_df = (
    final_predictions_df.groupby([
        "model",
        "method"
    ])
    .agg(
        corrected_errors=(
            "error_corrected", "sum"
        ),
        new_errors=(
            "new_error_created", "sum"
        )
    )
    .reset_index()
)

final_error_changes_df["net_correct_gain"] = (
    final_error_changes_df["corrected_errors"]
    - final_error_changes_df["new_errors"]
)

# ------------------------------------------------------------
# 13. Human performance on the same test subset
# ------------------------------------------------------------

final_human_trials = int(
    final_test_df["human_trials"].sum()
)

final_human_correct = int(
    final_test_df["correct_responses"].sum()
)

final_human_accuracy = (
    final_human_correct / final_human_trials
)

assert final_human_trials == 4384

final_summary_df["human_accuracy"] = (
    final_human_accuracy
)

final_summary_df["human_difference_pp"] = (
    final_summary_df["accuracy"]
    - final_human_accuracy
) * 100

# ------------------------------------------------------------
# 14. Display final results
# ------------------------------------------------------------

print("\nFINAL TEST RESULTS")

display(
    final_summary_df.round(4)
)

print("\nACCURACY COMPARISON (%)")

display(
    final_summary_df.pivot(
        index="model",
        columns="method",
        values="accuracy"
    ).reindex(
        index=FINAL_MODELS,
        columns=FINAL_METHODS
    ).mul(100).round(2)
)

print("\nMACRO F1 COMPARISON")

display(
    final_summary_df.pivot(
        index="model",
        columns="method",
        values="macro_f1"
    ).reindex(
        index=FINAL_MODELS,
        columns=FINAL_METHODS
    ).round(4)
)

print("\nERROR CORRECTION")

display(final_error_changes_df)

print(
    "\nHuman test accuracy:",
    round(final_human_accuracy * 100, 2),
    "%"
)

# ------------------------------------------------------------
# 15. Main performance figure
# ------------------------------------------------------------

plot_df = final_summary_df.copy()

plot_df["accuracy_pct"] = (
    plot_df["accuracy"] * 100
)

fig, ax = plt.subplots(
    figsize=(15, 6)
)

sns.barplot(
    data=plot_df,
    x="model",
    y="accuracy_pct",
    hue="method",
    order=FINAL_MODELS,
    hue_order=FINAL_METHODS,
    errorbar=None,
    ax=ax
)

ax.axhline(
    final_human_accuracy * 100,
    linestyle="--",
    color="black",
    label="Human"
)

ax.set_ylim(0, 100)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Final Test Performance Comparison")

ax.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

fig.tight_layout()

fig.savefig(
    FINAL_DIR / "001_final_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 16. Performance gain and systematic errors
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 3,
    figsize=(19, 5)
)

for ax, metric, title in [

    (
        axes[0],
        "accuracy_change_pp",
        "Accuracy Change (pp)"
    ),

    (
        axes[1],
        "false_clock_reduction",
        "False Clock Reduction"
    ),

    (
        axes[2],
        "false_knife_reduction",
        "False Knife Reduction"
    )
]:

    matrix = final_summary_df.pivot(
        index="model",
        columns="method",
        values=metric
    ).reindex(
        index=FINAL_MODELS,
        columns=FINAL_METHODS[1:]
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

fig.tight_layout()

fig.savefig(
    FINAL_DIR / "002_method_effects.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 17. Save results
# ------------------------------------------------------------

final_clipping_df = pd.DataFrame(
    final_clipping_records
)

final_tables = {

    "final_summary": final_summary_df,

    "dataset_results": final_dataset_df,

    "category_results": final_class_df,

    "error_changes": final_error_changes_df,

    "clipping_diagnostics": final_clipping_df
}

for name, frame in final_tables.items():

    frame.to_csv(
        FINAL_DIR / f"{name}.csv",
        index=False
    )

final_predictions_df.to_parquet(
    FINAL_DIR / "final_predictions.parquet",
    index=False
)

final_test_df[
    IP_KEYS + [
        "split",
        "human_trials",
        "correct_responses",
        "human_accuracy"
    ]
].to_parquet(
    FINAL_DIR / "human_test_reference.parquet",
    index=False
)

# ------------------------------------------------------------
# 18. Integrity checks
# ------------------------------------------------------------

assert len(final_summary_df) == 25

assert len(final_predictions_df) == (
    1096 * 5 * 5
)

assert len(final_class_df) == (
    5 * 5 * 16
)

assert final_predictions_df[
    "split"
].eq("test").all()

assert not final_predictions_df.duplicated(
    IP_KEYS + ["model", "method"]
).any()

assert final_predictions_df.groupby([
    "model",
    "method"
]).size().eq(1096).all()

assert final_summary_df[
    "accuracy"
].between(0, 1).all()

del final_filtered_images
del final_rgb_images

gc.collect()

print("\n" + "=" * 60)
print("FINAL TEST EVALUATION COMPLETED")
print("=" * 60)

print("Models:", len(FINAL_MODELS))
print("Methods:", len(FINAL_METHODS))
print("Test images:", final_n)

print(
    "Test source groups:",
    final_test_df["source_id"].nunique()
)

print(
    "Total prediction records:",
    len(final_predictions_df)
)

print(
    "New GPU predictions:",
    final_new_predictions
)

print("Category refitting runs:", 15)
print("New hyperparameter searches: 0")
print("Saved tables:", len(final_tables))
print("Saved figures: 2")
print("Original predictions modified: 0")

print(
    "Elapsed seconds:",
    round(
        time.perf_counter() - final_start,
        2
    )
)
