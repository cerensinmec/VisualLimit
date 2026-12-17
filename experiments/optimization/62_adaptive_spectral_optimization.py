# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 323
# ============================================================
# ADAPTIVE SPECTRAL OPTIMIZATION (ASO)
# ============================================================

import time
import gc
import json
import joblib
import hashlib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import f1_score

aso_start = time.perf_counter()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

ASO_DIR = PROJECT_DIR / "adaptive_spectral_optimization"

ASO_CACHE_DIR = ASO_DIR / "checkpoints"
ASO_MODEL_DIR = ASO_DIR / "selectors"

for directory in [
    ASO_DIR,
    ASO_CACHE_DIR,
    ASO_MODEL_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

ASO_MODELS = list(AI_MODEL_CONFIGS)
ASO_SEEDS = [42, 123, 2026]
ASO_BATCH_SIZE = 32

ASO_FILTERS = {
    "original": [1.0, 1.0, 1.0, 1.0],
    "mild_denoising": [1.0, 1.0, 1.0, 0.75],
    "strong_denoising": [1.0, 1.0, 1.0, 0.50],
    "structure_enhancement": [1.10, 1.20, 1.0, 0.80],
    "detail_enhancement": [1.0, 1.0, 1.25, 1.10],
    "balanced_enhancement": [1.10, 1.15, 1.15, 0.75],
    "contrast_enhancement": [1.25, 1.25, 1.25, 1.25]
}

ASO_FILTER_NAMES = list(ASO_FILTERS)
ASO_CATEGORIES = np.asarray(AI_CATEGORY_ORDER)

assert len(ASO_MODELS) == 5
assert len(ASO_FILTERS) == 7

# ------------------------------------------------------------
# 2. Training and validation images
# ------------------------------------------------------------

aso_train_df = ablation_sample_df.copy()

aso_val_df = ai_inference_df.loc[
    ai_inference_df["split"].isin(
        ["val", "validation"]
    )
].copy()

aso_data_df = (
    pd.concat(
        [aso_train_df, aso_val_df],
        ignore_index=True
    )
    .sort_values(IP_KEYS)
    .reset_index(drop=True)
)

aso_train_mask = aso_data_df[
    "split"
].eq("train").to_numpy()

aso_val_mask = aso_data_df[
    "split"
].isin(["val", "validation"]).to_numpy()

assert aso_train_mask.sum() == 520
assert aso_val_mask.sum() == 1104
assert not aso_data_df["split"].eq("test").any()

assert not aso_data_df.duplicated(
    IP_KEYS
).any()

assert set(
    aso_train_df["source_id"]
).isdisjoint(
    set(aso_val_df["source_id"])
)

aso_labels = aso_data_df[
    "category"
].to_numpy()

aso_label_indices = np.array([
    list(ASO_CATEGORIES).index(label)
    for label in aso_labels
])

print("Training images:", aso_train_mask.sum())
print("Validation images:", aso_val_mask.sum())
print("Test images:", 0)

# Checkpoint identity

aso_identity = hashlib.sha256(
    (
        aso_data_df[
            IP_KEYS + ["split", "image_sha256"]
        ].astype(str).to_csv(index=False)
        + json.dumps(ASO_FILTERS, sort_keys=True)
        + "ASO_v1"
    ).encode()
).hexdigest()

# ------------------------------------------------------------
# 3. Fourier representation
# ------------------------------------------------------------

def aso_fourier(rgb):

    rgb = np.asarray(rgb, dtype=np.float64)

    height, width = rgb.shape[:2]

    fy = np.fft.fftfreq(height)
    fx = np.fft.fftfreq(width)

    radius = np.sqrt(
        fy[:, None] ** 2
        + fx[None, :] ** 2
    )

    band_indices = np.digitize(
        radius,
        bins=[0.05, 0.15, 0.30]
    )

    spectrum = np.fft.fft2(
        rgb,
        axes=(0, 1)
    )

    return spectrum, band_indices


def aso_apply_filter(
    spectrum,
    band_indices,
    weights
):

    gain = np.asarray(
        weights,
        dtype=np.float64
    )[band_indices]

    # Preserve DC / mean intensity.
    gain[0, 0] = 1.0

    reconstructed = np.fft.ifft2(
        spectrum * gain[:, :, None],
        axes=(0, 1)
    )

    assert np.max(
        np.abs(reconstructed.imag)
    ) < 1e-8

    reconstructed = reconstructed.real

    clipping_rate = np.mean(
        (reconstructed < -1e-8)
        | (reconstructed > 255 + 1e-8)
    )

    output = np.rint(
        np.clip(reconstructed, 0, 255)
    ).astype(np.uint8)

    return output, float(clipping_rate)

# ------------------------------------------------------------
# 4. Compact spectral feature vector
# ------------------------------------------------------------

ASO_FEATURE_NAMES = [
    "energy_very_low",
    "energy_low",
    "energy_middle",
    "energy_high",
    "rms_contrast",
    "intensity_range",
    "mean_intensity",
    "spectral_entropy",
    "gradient_strength"
]


def aso_extract_features(rgb):

    gray = (
        rgb[:, :, 0].astype(np.float64) * 0.299
        + rgb[:, :, 1].astype(np.float64) * 0.587
        + rgb[:, :, 2].astype(np.float64) * 0.114
    ) / 255.0

    height, width = gray.shape

    radius = np.sqrt(
        np.fft.fftfreq(height)[:, None] ** 2
        + np.fft.fftfreq(width)[None, :] ** 2
    )

    spectrum = np.fft.fft2(gray)

    power = np.abs(spectrum) ** 2

    # Exclude DC from spectral energy measurements.
    power[0, 0] = 0

    total_energy = power.sum()

    band_indices = np.digitize(
        radius,
        bins=[0.05, 0.15, 0.30]
    )

    energy_ratios = [
        power[band_indices == band].sum()
        / (total_energy + 1e-12)
        for band in range(4)
    ]

    distribution = (
        power.ravel()
        / (total_energy + 1e-12)
    )

    nonzero = distribution[
        distribution > 0
    ]

    entropy = (
        -np.sum(nonzero * np.log(nonzero))
        / np.log(max(gray.size, 2))
    )

    gradient_y, gradient_x = np.gradient(gray)

    gradient_strength = np.mean(
        np.sqrt(
            gradient_x ** 2
            + gradient_y ** 2
        )
    )

    return np.array(
        energy_ratios + [
            gray.std(),
            np.percentile(gray, 95)
            - np.percentile(gray, 5),
            gray.mean(),
            entropy,
            gradient_strength
        ],
        dtype=np.float64
    )

# ------------------------------------------------------------
# 5. Mathematical validation
# ------------------------------------------------------------

rng = np.random.default_rng(42)

test_rgb = rng.integers(
    0, 256,
    size=(128, 128, 3),
    dtype=np.uint8
)

test_spectrum, test_bands = aso_fourier(
    test_rgb
)

reconstructed, _ = aso_apply_filter(
    test_spectrum,
    test_bands,
    ASO_FILTERS["original"]
)

np.testing.assert_array_equal(
    reconstructed,
    test_rgb
)

constant_rgb = np.full(
    (128, 128, 3),
    127,
    dtype=np.uint8
)

constant_spectrum, constant_bands = (
    aso_fourier(constant_rgb)
)

for weights in ASO_FILTERS.values():

    reconstructed, _ = aso_apply_filter(
        constant_spectrum,
        constant_bands,
        weights
    )

    np.testing.assert_array_equal(
        reconstructed,
        constant_rgb
    )

assert np.isfinite(
    aso_extract_features(constant_rgb)
).all()

print("Fourier identity and DC tests: PASSED")

# ------------------------------------------------------------
# 6. Prepare filtered images once
# ------------------------------------------------------------

aso_image_paths = aso_data_df[
    "local_image_path"
].tolist()

aso_feature_records = []
aso_clipping_records = []

# Store filtered images locally rather than in RAM.

ASO_LOCAL_DIR = (
    AI_LOCAL_IMAGE_DIR
    / "aso"
    / aso_identity[:16]
)

ASO_LOCAL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

for filter_name in ASO_FILTER_NAMES[1:]:

    (
        ASO_LOCAL_DIR / filter_name
    ).mkdir(
        parents=True,
        exist_ok=True
    )

for index, path in enumerate(aso_image_paths):

    with Image.open(path) as image:

        rgb = np.asarray(
            image.convert("RGB")
        )

    aso_feature_records.append(
        aso_extract_features(rgb)
    )

    spectrum, band_indices = aso_fourier(rgb)

    for filter_name in ASO_FILTER_NAMES[1:]:

        filtered, clipping_rate = (
            aso_apply_filter(
                spectrum,
                band_indices,
                ASO_FILTERS[filter_name]
            )
        )

        destination = (
            ASO_LOCAL_DIR
            / filter_name
            / f"{index:05d}.png"
        )

        if not destination.exists():

            Image.fromarray(filtered).save(
                destination
            )

        aso_clipping_records.append({
            "image_index": index,
            "filter": filter_name,
            "clipping_rate": clipping_rate
        })

    if (index + 1) % 400 == 0:

        print(
            "Prepared:",
            index + 1,
            "/",
            len(aso_data_df)
        )

aso_X = np.vstack(
    aso_feature_records
)

aso_clipping_df = pd.DataFrame(
    aso_clipping_records
)

assert aso_X.shape == (
    len(aso_data_df),
    len(ASO_FEATURE_NAMES)
)

assert np.isfinite(aso_X).all()

print("Feature matrix:", aso_X.shape)

# ------------------------------------------------------------
# 7. Evaluation function
# ------------------------------------------------------------

def aso_metrics(labels, predictions):

    labels = np.asarray(labels)
    predictions = np.asarray(predictions)

    return {

        "accuracy": float(
            np.mean(labels == predictions)
        ),

        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=ASO_CATEGORIES,
                average="macro",
                zero_division=0
            )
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


def aso_predict_categories(probabilities):

    scores = (
        probabilities.astype(np.float64)
        @ AI_MAPPING_MATRIX
    )

    indices = np.flip(
        np.argsort(scores, axis=1),
        axis=1
    )[:, 0]

    return ASO_CATEGORIES[indices]

# ------------------------------------------------------------
# 8. Five-model filter evaluation
# ------------------------------------------------------------

aso_fixed_records = []
aso_seed_records = []
aso_selected_records = []
aso_prediction_parts = []
aso_importance_records = []

aso_new_predictions = 0
aso_cached_predictions = 0

for model_name in ASO_MODELS:

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    model_dir = (
        AI_PREDICTION_DIR / model_name
    )

    original_predictions = pd.read_parquet(
        model_dir / "predictions.parquet"
    )

    row_order = pd.read_csv(
        model_dir / "output_row_order.csv",
        dtype=str,
        keep_default_na=False
    )

    pd.testing.assert_frame_equal(
        original_predictions[
            IP_KEYS + ["split"]
        ].astype(str).reset_index(drop=True),

        row_order[
            IP_KEYS + ["split"]
        ].astype(str).reset_index(drop=True)
    )

    original_predictions[
        "_probability_index"
    ] = np.arange(
        len(original_predictions)
    )

    aligned = aso_data_df[
        IP_KEYS + ["split", "image_sha256"]
    ].merge(
        original_predictions[
            IP_KEYS + [
                "split",
                "image_sha256",
                "predicted_category",
                "_probability_index"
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

    # Original predictions are reused.

    filter_probabilities = [
        original_probs.astype(np.float32)
    ]

    original_labels = aso_predict_categories(
        original_probs
    )

    np.testing.assert_array_equal(
        original_labels,
        aligned["predicted_category"].to_numpy()
    )

    model = None
    transform = None

    # --------------------------------------------------------
    # 9. Resumable filter inference
    # --------------------------------------------------------

    for filter_name in ASO_FILTER_NAMES[1:]:

        checkpoint = (
            ASO_CACHE_DIR
            / f"{model_name}_{filter_name}_{aso_identity[:16]}.npz"
        )

        if checkpoint.exists():

            with np.load(checkpoint) as saved:

                probabilities = saved[
                    "probabilities"
                ]

                assert str(
                    saved["identity"].item()
                ) == aso_identity

            assert probabilities.shape == (
                len(aso_data_df), 1000
            )

            assert np.isfinite(
                probabilities
            ).all()

            np.testing.assert_allclose(
                probabilities.sum(axis=1),
                1,
                atol=1e-6
            )

            aso_cached_predictions += len(
                probabilities
            )

            print(filter_name, "| Cached")

        else:

            if model is None:

                config = AI_MODEL_CONFIGS[
                    model_name
                ]

                model = config["builder"](
                    weights=config["weights"]
                ).to(
                    AI_DEVICE
                ).float().eval()

                model.requires_grad_(False)

                transform = (
                    config["weights"].transforms()
                )

            probability_parts = []

            for start in range(
                0,
                len(aso_data_df),
                ASO_BATCH_SIZE
            ):

                end = min(
                    start + ASO_BATCH_SIZE,
                    len(aso_data_df)
                )

                batch_images = []

                for index in range(start, end):

                    path = (
                        ASO_LOCAL_DIR
                        / filter_name
                        / f"{index:05d}.png"
                    )

                    with Image.open(path) as image:

                        batch_images.append(
                            transform(
                                image.convert("RGB")
                            )
                        )

                batch = torch.stack(
                    batch_images
                ).to(AI_DEVICE)

                with torch.inference_mode():

                    logits = model(batch)

                    probabilities = torch.softmax(
                        logits,
                        dim=1
                    ).cpu().numpy()

                probability_parts.append(
                    probabilities
                )

            probabilities = np.concatenate(
                probability_parts,
                axis=0
            ).astype(np.float32)

            assert probabilities.shape == (
                len(aso_data_df), 1000
            )

            assert np.isfinite(
                probabilities
            ).all()

            np.testing.assert_allclose(
                probabilities.sum(axis=1),
                1,
                atol=1e-6
            )

            # Atomic checkpoint write.

            temporary = checkpoint.with_suffix(
                ".tmp.npz"
            )

            np.savez(
                temporary,
                probabilities=probabilities,
                identity=aso_identity
            )

            temporary.replace(checkpoint)

            aso_new_predictions += len(
                probabilities
            )

            print(filter_name, "| Completed")

        filter_probabilities.append(
            probabilities
        )

    if model is not None:

        del model
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Shape: images x filters x ImageNet classes.

    probability_cube = np.stack(
        filter_probabilities,
        axis=1
    )

    prediction_matrix = np.column_stack([
        aso_predict_categories(
            probability_cube[:, index, :]
        )
        for index in range(len(ASO_FILTERS))
    ])

    correctness_matrix = (
        prediction_matrix
        == aso_labels[:, None]
    ).astype(np.float64)

    # --------------------------------------------------------
    # 10. Fixed filter baselines
    # --------------------------------------------------------

    fixed_candidates = []

    for index, filter_name in enumerate(
        ASO_FILTER_NAMES
    ):

        metrics = aso_metrics(
            aso_labels[aso_val_mask],
            prediction_matrix[
                aso_val_mask, index
            ]
        )

        record = {
            "model": model_name,
            "filter": filter_name,
            "filter_index": index,
            **metrics
        }

        aso_fixed_records.append(record)
        fixed_candidates.append(record)

    best_fixed = sorted(
        fixed_candidates,
        key=lambda item: (
            -item["accuracy"],
            -item["macro_f1"],
            item["filter_index"]
        )
    )[0]

    baseline = fixed_candidates[0]

    # --------------------------------------------------------
    # 11. Learn adaptive filter selection
    # --------------------------------------------------------

    selectors = []
    seed_utilities = []

    for seed in ASO_SEEDS:

        selector = RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=12,
            random_state=seed,
            n_jobs=2
        )

        # Targets: correctness of each candidate filter.
        # Only training images are used.

        selector.fit(
            aso_X[aso_train_mask],
            correctness_matrix[aso_train_mask]
        )

        utilities = selector.predict(
            aso_X[aso_val_mask]
        )

        assert utilities.shape == (
            aso_val_mask.sum(),
            len(ASO_FILTERS)
        )

        selected_indices = np.argmax(
            utilities,
            axis=1
        )

        selected_predictions = (
            prediction_matrix[aso_val_mask][
                np.arange(aso_val_mask.sum()),
                selected_indices
            ]
        )

        metrics = aso_metrics(
            aso_labels[aso_val_mask],
            selected_predictions
        )

        aso_seed_records.append({
            "model": model_name,
            "seed": seed,
            **metrics
        })

        selectors.append(selector)
        seed_utilities.append(utilities)

        for feature, importance in zip(
            ASO_FEATURE_NAMES,
            selector.feature_importances_
        ):

            aso_importance_records.append({
                "model": model_name,
                "seed": seed,
                "feature": feature,
                "importance": importance
            })

    # Average the utilities of all three seeds.
    # No best-seed selection.

    mean_utilities = np.mean(
        seed_utilities,
        axis=0
    )

    adaptive_indices = np.argmax(
        mean_utilities,
        axis=1
    )

    adaptive_predictions = (
        prediction_matrix[aso_val_mask][
            np.arange(aso_val_mask.sum()),
            adaptive_indices
        ]
    )

    adaptive_metrics = aso_metrics(
        aso_labels[aso_val_mask],
        adaptive_predictions
    )

    # --------------------------------------------------------
    # 12. Select the spectral policy using validation
    # --------------------------------------------------------

    policy_candidates = [

        {
            "policy": "Original",
            "priority": 0,
            "indices": np.zeros(
                aso_val_mask.sum(),
                dtype=int
            ),
            **aso_metrics(
                aso_labels[aso_val_mask],
                original_labels[aso_val_mask]
            )
        },

        {
            "policy": "Best Fixed",
            "priority": 1,
            "indices": np.full(
                aso_val_mask.sum(),
                best_fixed["filter_index"],
                dtype=int
            ),
            **{
                key: best_fixed[key]
                for key in [
                    "accuracy",
                    "macro_f1",
                    "false_clock",
                    "false_knife"
                ]
            }
        },

        {
            "policy": "Adaptive",
            "priority": 2,
            "indices": adaptive_indices,
            **adaptive_metrics
        }
    ]

    # Primary criterion: accuracy.
    # Secondary criterion: macro F1.
    # Prefer the simpler policy when tied.

    selected_policy = sorted(
        policy_candidates,
        key=lambda item: (
            -item["accuracy"],
            -item["macro_f1"],
            item["priority"]
        )
    )[0]

    aso_selected_records.append({

        "model": model_name,

        "baseline_accuracy":
            baseline["accuracy"],

        "best_fixed_filter":
            best_fixed["filter"],

        "best_fixed_accuracy":
            best_fixed["accuracy"],

        "adaptive_accuracy":
            adaptive_metrics["accuracy"],

        "adaptive_macro_f1":
            adaptive_metrics["macro_f1"],

        "baseline_false_clock":
            baseline["false_clock"],

        "adaptive_false_clock":
            adaptive_metrics["false_clock"],

        "baseline_false_knife":
            baseline["false_knife"],

        "adaptive_false_knife":
            adaptive_metrics["false_knife"],

        "selected_policy":
            selected_policy["policy"],

        "selected_accuracy":
            selected_policy["accuracy"]
    })

    # --------------------------------------------------------
    # 13. Save learned selectors and frozen configuration
    # --------------------------------------------------------

    joblib.dump(
        selectors,
        ASO_MODEL_DIR / f"{model_name}.joblib"
    )

    configuration = {

        "model": model_name,
        "filters": ASO_FILTERS,
        "filter_order": ASO_FILTER_NAMES,
        "feature_names": ASO_FEATURE_NAMES,
        "seeds": ASO_SEEDS,

        "selected_policy":
            selected_policy["policy"],

        "best_fixed_filter":
            best_fixed["filter"],

        "selection_split": "validation",
        "test_evaluated": False,
        "identity": aso_identity
    }

    with open(
        ASO_MODEL_DIR / f"{model_name}.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=2
        )

    # --------------------------------------------------------
    # 14. Save paired validation predictions
    # --------------------------------------------------------

    validation_cube = probability_cube[
        aso_val_mask
    ]

    validation_predictions = prediction_matrix[
        aso_val_mask
    ]

    validation_indices = np.arange(
        aso_val_mask.sum()
    )

    for policy in policy_candidates:

        indices = policy["indices"]

        predictions = validation_predictions[
            validation_indices,
            indices
        ]

        part = aso_data_df.loc[
            aso_val_mask,
            IP_KEYS + ["split"]
        ].copy()

        part["model"] = model_name
        part["policy"] = policy["policy"]

        part["selected_filter"] = np.asarray(
            ASO_FILTER_NAMES
        )[indices]

        part["predicted_category"] = predictions

        part["correct"] = (
            predictions
            == aso_labels[aso_val_mask]
        )

        aso_prediction_parts.append(part)

    # Save adaptive probabilities for the later hybrid experiment.

    np.savez(
        ASO_DIR / f"{model_name}_adaptive_validation.npz",

        probabilities=validation_cube[
            validation_indices,
            adaptive_indices
        ],

        selected_filter_indices=adaptive_indices,

        identity=aso_identity
    )

    print(
        "Baseline:",
        round(baseline["accuracy"] * 100, 2)
    )

    print(
        "Best fixed:",
        best_fixed["filter"],
        round(best_fixed["accuracy"] * 100, 2)
    )

    print(
        "Adaptive:",
        round(adaptive_metrics["accuracy"] * 100, 2)
    )

    print(
        "Selected policy:",
        selected_policy["policy"]
    )

    del probability_cube
    del filter_probabilities
    del validation_cube

    gc.collect()

# ------------------------------------------------------------
# 15. Combine results
# ------------------------------------------------------------

aso_fixed_df = pd.DataFrame(
    aso_fixed_records
)

aso_seed_df = pd.DataFrame(
    aso_seed_records
)

aso_summary_df = pd.DataFrame(
    aso_selected_records
)

aso_predictions_df = pd.concat(
    aso_prediction_parts,
    ignore_index=True
)

aso_importance_df = pd.DataFrame(
    aso_importance_records
)

aso_summary_df["adaptive_gain_pp"] = (
    aso_summary_df["adaptive_accuracy"]
    - aso_summary_df["baseline_accuracy"]
) * 100

aso_summary_df["selected_gain_pp"] = (
    aso_summary_df["selected_accuracy"]
    - aso_summary_df["baseline_accuracy"]
) * 100

aso_summary_df["false_clock_reduction"] = (
    aso_summary_df["baseline_false_clock"]
    - aso_summary_df["adaptive_false_clock"]
)

aso_summary_df["false_knife_reduction"] = (
    aso_summary_df["baseline_false_knife"]
    - aso_summary_df["adaptive_false_knife"]
)

# ------------------------------------------------------------
# 16. Three-seed stability
# ------------------------------------------------------------

aso_stability_df = (
    aso_seed_df.groupby("model")
    .agg(
        runs=("seed", "size"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std")
    )
    .reset_index()
)

# ------------------------------------------------------------
# 17. Dataset and filter selection analysis
# ------------------------------------------------------------

aso_dataset_df = (
    aso_predictions_df.groupby([
        "model",
        "dataset",
        "policy"
    ])
    .agg(
        images=("correct", "size"),
        accuracy=("correct", "mean")
    )
    .reset_index()
)

aso_filter_usage_df = (
    aso_predictions_df.loc[
        aso_predictions_df["policy"].eq(
            "Adaptive"
        )
    ]
    .groupby([
        "model",
        "dataset",
        "selected_filter"
    ])
    .size()
    .reset_index(name="images")
)

aso_filter_usage_df["usage_pct"] = (
    aso_filter_usage_df["images"]
    / aso_filter_usage_df.groupby([
        "model",
        "dataset"
    ])["images"].transform("sum")
    * 100
)

# ------------------------------------------------------------
# 18. Results
# ------------------------------------------------------------

print("\nADAPTIVE SPECTRAL OPTIMIZATION RESULTS")

display(
    aso_summary_df.round(4)
)

print("\nTHREE-SEED STABILITY")

display(
    aso_stability_df.round(5)
)

print("\nCLIPPING DIAGNOSTICS")

display(
    aso_clipping_df.groupby("filter")
    ["clipping_rate"]
    .agg(["mean", "max"])
    .mul(100)
    .round(3)
)

# ------------------------------------------------------------
# 19. Main performance figure
# ------------------------------------------------------------

plot_df = aso_summary_df.melt(
    id_vars="model",

    value_vars=[
        "baseline_accuracy",
        "best_fixed_accuracy",
        "adaptive_accuracy"
    ],

    var_name="method",
    value_name="accuracy"
)

plot_df["accuracy_pct"] = (
    plot_df["accuracy"] * 100
)

plot_df["method"] = plot_df[
    "method"
].map({
    "baseline_accuracy": "Original",
    "best_fixed_accuracy": "Best Fixed",
    "adaptive_accuracy": "Adaptive"
})

fig, ax = plt.subplots(
    figsize=(13, 6)
)

sns.barplot(
    data=plot_df,
    x="model",
    y="accuracy_pct",
    hue="method",
    errorbar=None,
    ax=ax
)

for bars in ax.containers:

    ax.bar_label(
        bars,
        fmt="%.1f",
        fontsize=9
    )

ax.set_ylim(0, 100)
ax.set_ylabel("Accuracy (%)")

ax.set_title(
    "Adaptive Spectral Optimization - Validation"
)

fig.tight_layout()

fig.savefig(
    ASO_DIR / "001_performance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 20. Adaptive filter usage
# ------------------------------------------------------------

usage_matrix = (
    aso_predictions_df.loc[
        aso_predictions_df["policy"].eq(
            "Adaptive"
        )
    ]
    .groupby([
        "model",
        "selected_filter"
    ])
    .size()
    .unstack(fill_value=0)
    .reindex(
        index=ASO_MODELS,
        columns=ASO_FILTER_NAMES,
        fill_value=0
    )
)

usage_matrix = (
    usage_matrix.div(
        usage_matrix.sum(axis=1),
        axis=0
    ) * 100
)

fig, ax = plt.subplots(
    figsize=(13, 5)
)

sns.heatmap(
    usage_matrix,
    annot=True,
    fmt=".1f",
    cmap="Blues",
    linewidths=0.5,
    ax=ax
)

ax.set_title(
    "Adaptive Filter Selection Distribution (%)"
)

ax.set_xlabel("Selected filter")

fig.tight_layout()

fig.savefig(
    ASO_DIR / "002_filter_selection.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 21. Save outputs
# ------------------------------------------------------------

aso_tables = {
    "fixed_filter_results": aso_fixed_df,
    "adaptive_summary": aso_summary_df,
    "seed_results": aso_seed_df,
    "seed_stability": aso_stability_df,
    "dataset_results": aso_dataset_df,
    "filter_usage": aso_filter_usage_df,
    "feature_importance": aso_importance_df,
    "clipping_diagnostics": aso_clipping_df
}

for name, frame in aso_tables.items():

    frame.to_csv(
        ASO_DIR / f"{name}.csv",
        index=False
    )

aso_predictions_df.to_parquet(
    ASO_DIR / "validation_predictions.parquet",
    index=False
)

aso_data_df[
    IP_KEYS + ["split", "image_sha256"]
].to_csv(
    ASO_DIR / "image_row_order.csv",
    index=False
)

np.save(
    ASO_DIR / "spectral_features.npy",
    aso_X
)

# ------------------------------------------------------------
# 22. Final integrity checks
# ------------------------------------------------------------

assert len(aso_fixed_df) == 35
assert len(aso_seed_df) == 15
assert len(aso_summary_df) == 5

assert len(aso_predictions_df) == (
    1104 * 5 * 3
)

assert not aso_predictions_df.duplicated(
    IP_KEYS + ["model", "policy"]
).any()

assert not aso_predictions_df[
    "split"
].eq("test").any()

assert aso_stability_df[
    "runs"
].eq(3).all()

assert (
    aso_summary_df["selected_gain_pp"]
    >= -1e-10
).all()

expected_inference = (
    len(aso_data_df)
    * len(ASO_MODELS)
    * (len(ASO_FILTERS) - 1)
)

assert (
    aso_new_predictions
    + aso_cached_predictions
    == expected_inference
)

print("\n" + "=" * 60)
print("ADAPTIVE SPECTRAL OPTIMIZATION COMPLETED")
print("=" * 60)

print("Models:", len(ASO_MODELS))
print("Filters:", len(ASO_FILTERS))
print("Training images:", aso_train_mask.sum())
print("Validation images:", aso_val_mask.sum())
print("Selector training runs:", len(aso_seed_df))

print(
    "Models improved by adaptive selection:",
    aso_summary_df["adaptive_gain_pp"]
    .gt(0).sum()
)

print(
    "Models selecting adaptive policy:",
    aso_summary_df["selected_policy"]
    .eq("Adaptive").sum()
)

print(
    "Mean adaptive accuracy gain (pp):",
    round(
        aso_summary_df[
            "adaptive_gain_pp"
        ].mean(),
        3
    )
)

print("New GPU predictions:", aso_new_predictions)
print("Cached predictions:", aso_cached_predictions)
print("Saved tables:", len(aso_tables))
print("Saved figures:", 2)
print("Test images used: 0")
print("Original predictions modified: 0")

print(
    "Elapsed seconds:",
    round(
        time.perf_counter() - aso_start,
        2
    )
)
