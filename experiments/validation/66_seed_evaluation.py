# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 331
# ============================================================
# RESTORE FINAL EXPERIMENT COMPONENTS
# ============================================================

import json
import joblib
import numpy as np
import pandas as pd
import torch

from PIL import Image
from pathlib import Path
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, f1_score

# ------------------------------------------------------------
# 1. Restore directories and configurations
# ------------------------------------------------------------

FINAL_DIR = PROJECT_DIR / "final_evaluation"

ASO_DIR = PROJECT_DIR / "adaptive_spectral_optimization"
ASO_MODEL_DIR = ASO_DIR / "selectors"
ASO_CACHE_DIR = ASO_DIR / "checkpoints"

FINAL_MODELS = list(AI_MODEL_CONFIGS)
FINAL_CATEGORIES = np.asarray(AI_CATEGORY_ORDER)

SEED_RESULTS_DIR = PROJECT_DIR / "seed_evaluation"
SEED_RESULTS_DIR.mkdir(exist_ok=True)

with open(
    FINAL_DIR / "frozen_experiment_config.json",
    encoding="utf-8"
) as file:
    frozen_config = json.load(file)

final_category_configs = frozen_config["category"]
final_spectral_configs = frozen_config["spectral"]

ASO_FILTERS = final_spectral_configs[
    FINAL_MODELS[0]
]["filters"]

ASO_FILTER_NAMES = final_spectral_configs[
    FINAL_MODELS[0]
]["filter_order"]

ASO_FEATURE_NAMES = final_spectral_configs[
    FINAL_MODELS[0]
]["feature_names"]

BA_SEEDS = [42, 123, 2026]

# ------------------------------------------------------------
# 2. Restore trained selectors
# ------------------------------------------------------------

final_selectors = {}

for model_name in FINAL_MODELS:

    selectors = joblib.load(
        ASO_MODEL_DIR / f"{model_name}.joblib"
    )

    assert len(selectors) == 3

    assert [
        selector.random_state
        for selector in selectors
    ] == BA_SEEDS

    final_selectors[model_name] = selectors

    print(
        model_name,
        "| Restored selectors:",
        len(selectors)
    )

# ------------------------------------------------------------
# 3. Restore test dataset
# ------------------------------------------------------------

final_test_df = (
    ai_split_df.loc[
        ai_split_df["split"].eq("test")
    ]
    .sort_values(IP_KEYS)
    .reset_index(drop=True)
    .copy()
)

assert len(final_test_df) == 1096

assert final_test_df["source_id"].nunique() == 1050

assert not final_test_df.duplicated(IP_KEYS).any()

final_labels = final_test_df["category"].to_numpy()

# ------------------------------------------------------------
# 4. Restore Fourier functions
# ------------------------------------------------------------

def aso_fourier(rgb):

    rgb = np.asarray(rgb, dtype=np.float64)

    height, width = rgb.shape[:2]

    radius = np.sqrt(
        np.fft.fftfreq(height)[:, None] ** 2
        + np.fft.fftfreq(width)[None, :] ** 2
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


def aso_apply_filter(spectrum, band_indices, weights):

    gain = np.asarray(
        weights,
        dtype=np.float64
    )[band_indices]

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
# 5. Restore compact spectral feature extraction
# ------------------------------------------------------------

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

    power = np.abs(
        np.fft.fft2(gray)
    ) ** 2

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

    nonzero = distribution[distribution > 0]

    entropy = (
        -np.sum(nonzero * np.log(nonzero))
        / np.log(max(gray.size, 2))
    )

    gradient_y, gradient_x = np.gradient(gray)

    gradient_strength = np.mean(
        np.sqrt(
            gradient_x ** 2 + gradient_y ** 2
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
# 6. Restore category optimization
# ------------------------------------------------------------

CAL_CATEGORIES = list(AI_CATEGORY_ORDER)

CAL_CATEGORY_INDEX = {
    category: index
    for index, category in enumerate(CAL_CATEGORIES)
}

CAL_SUBCLASS_COUNTS = np.array([
    len(AI_CATEGORY_MAPPING[category])
    for category in CAL_CATEGORIES
], dtype=np.float64)

CAL_LOG_COUNTS = np.log(CAL_SUBCLASS_COUNTS)

CAL_SUM_MATRIX = (
    AI_MAPPING_MATRIX
    * CAL_SUBCLASS_COUNTS[None, :]
)

BA_N_CLASSES = 16
BA_N_PARAMETERS = 33
BA_MAX_DROP = 0.05
BA_EPS = 1e-12

BA_CLOCK = CAL_CATEGORY_INDEX["clock"]
BA_KNIFE = CAL_CATEGORY_INDEX["knife"]

ba_log_counts = torch.tensor(
    CAL_LOG_COUNTS,
    dtype=torch.float64
)


def calibration_category_sums(probabilities):

    return (
        np.asarray(probabilities, dtype=np.float64)
        @ CAL_SUM_MATRIX
    )


def calibration_predict(sums, parameters, adaptive=True):

    scores = (
        np.log(sums + BA_EPS)
        - parameters[0] * CAL_LOG_COUNTS
        + parameters[1:17]
    )

    if adaptive:

        mapped_mass = np.clip(
            sums.sum(axis=1, keepdims=True),
            0, 1
        )

        scores += (
            (1 - mapped_mass)
            * parameters[17:]
        )

    ranking = np.flip(
        np.argsort(scores, axis=1),
        axis=1
    )

    return FINAL_CATEGORIES[ranking[:, 0]]


def ba_scores(sums, parameters):

    mapped_mass = sums.sum(
        dim=1,
        keepdim=True
    ).clamp(0, 1)

    return (
        torch.log(sums + BA_EPS)
        - parameters[0] * ba_log_counts
        + parameters[1:17]
        + (1 - mapped_mass) * parameters[17:]
    )


def ba_soft_metrics(probabilities, one_hot):

    tp = (probabilities * one_hot).sum(dim=0)

    fp = (
        probabilities * (1 - one_hot)
    ).sum(dim=0)

    support = one_hot.sum(dim=0)

    precision = tp / (
        probabilities.sum(dim=0) + BA_EPS
    )

    recall = tp / (support + BA_EPS)

    fpr = fp / (
        len(one_hot) - support + BA_EPS
    )

    return precision, recall, fpr


def ba_prepare_training(sums, indices):

    sums_tensor = torch.tensor(
        sums,
        dtype=torch.float64
    )

    indices_tensor = torch.tensor(
        indices,
        dtype=torch.long
    )

    one_hot = torch.nn.functional.one_hot(
        indices_tensor,
        num_classes=16
    ).to(torch.float64)

    reference = torch.zeros(
        33,
        dtype=torch.float64
    )

    reference[0] = 1.0

    with torch.no_grad():

        probabilities = torch.softmax(
            ba_scores(sums_tensor, reference),
            dim=1
        )

        precision, recall, _ = ba_soft_metrics(
            probabilities,
            one_hot
        )

    return {
        "sums": sums_tensor,
        "indices": indices_tensor,
        "one_hot": one_hot,
        "reference": reference,
        "baseline_precision": precision,
        "baseline_recall": recall
    }


def ba_objective(parameters, data, config):

    theta = torch.tensor(
        parameters,
        dtype=torch.float64,
        requires_grad=True
    )

    scores = ba_scores(data["sums"], theta)

    probabilities = torch.softmax(scores, dim=1)

    ce_loss = torch.nn.functional.cross_entropy(
        scores,
        data["indices"]
    )

    l2_loss = 0.5 * (
        (theta - data["reference"]) ** 2
    ).sum()

    precision, recall, fpr = ba_soft_metrics(
        probabilities,
        data["one_hot"]
    )

    fp_loss = (
        fpr[BA_CLOCK] + fpr[BA_KNIFE]
    ) / 2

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


def ba_fit(data, config, seed):

    rng = np.random.default_rng(seed)

    initial = rng.normal(0, 0.05, size=33)
    initial[0] = rng.uniform(0.5, 1.0)

    bounds = [(0.0, 1.0)] + [(-3.0, 3.0)] * 32

    history = [
        ba_objective(initial, data, config)[0]
    ]

    def callback(parameters):

        history.append(
            ba_objective(parameters, data, config)[0]
        )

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
# 7. Restore model loading
# ------------------------------------------------------------

AI_MODEL_CACHE_DIR = (
    PROJECT_DIR / "ai_evaluation" / "model_weights"
)

torch.hub.set_dir(str(AI_MODEL_CACHE_DIR))


def load_ai_model(model_name):

    config = AI_MODEL_CONFIGS[model_name]

    weights = config["weights"]

    model = config["builder"](
        weights=weights
    ).to(
        device=AI_DEVICE,
        dtype=torch.float32
    )

    model.eval()
    model.requires_grad_(False)

    return model, weights.transforms()

# ------------------------------------------------------------
# 8. Validate restored components
# ------------------------------------------------------------

rng = np.random.default_rng(42)

test_rgb = rng.integers(
    0, 256,
    size=(128, 128, 3),
    dtype=np.uint8
)

spectrum, bands = aso_fourier(test_rgb)

reconstructed, _ = aso_apply_filter(
    spectrum,
    bands,
    ASO_FILTERS["original"]
)

np.testing.assert_array_equal(
    reconstructed,
    test_rgb
)

assert aso_extract_features(test_rgb).shape == (9,)

assert np.isfinite(
    aso_extract_features(test_rgb)
).all()

np.testing.assert_allclose(
    CAL_SUM_MATRIX.sum(axis=0),
    CAL_SUBCLASS_COUNTS
)

# ------------------------------------------------------------
# 9. Summary
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("FINAL EXPERIMENT RESTORATION")
print("=" * 60)

print("Models:", len(FINAL_MODELS))
print("Test images:", len(final_test_df))
print("Test source groups:", final_test_df["source_id"].nunique())
print("Restored selectors:", sum(map(len, final_selectors.values())))
print("Frozen category configurations:", len(final_category_configs))
print("Spectral filters:", len(ASO_FILTER_NAMES))
print("Spectral features:", len(ASO_FEATURE_NAMES))
print("Seeds:", BA_SEEDS)
print("Fourier identity test: PASSED")
print("Category mapping test: PASSED")
print("New model training: 0")
print("New GPU predictions: 0")
print("Existing experiment results modified: 0")

print("\nREADY FOR THREE-SEED EVALUATION")

# %% Original notebook cell 332
# ============================================================
# THREE-SEED FINAL TEST EVALUATION
# ============================================================

import time
import gc
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

seed_start = time.perf_counter()

SEEDS = [42, 123, 2026]
SEED_BATCH_SIZE = 32

SEED_RESULTS_DIR = PROJECT_DIR / "seed_evaluation"
SEED_RESULTS_DIR.mkdir(exist_ok=True)

SEED_PARAMETER_DIR = SEED_RESULTS_DIR / "parameters"
SEED_PARAMETER_DIR.mkdir(exist_ok=True)

SEED_CACHE_DIR = SEED_RESULTS_DIR / "checkpoints"
SEED_CACHE_DIR.mkdir(exist_ok=True)

SEED_FIGURE_DIR = SEED_RESULTS_DIR / "figures"
SEED_FIGURE_DIR.mkdir(exist_ok=True)

seed_categories = np.asarray(AI_CATEGORY_ORDER)

seed_category_index = {
    category: index
    for index, category in enumerate(seed_categories)
}

seed_records = []
seed_prediction_records = []
seed_convergence_records = []
seed_validation_records = []

new_gpu_predictions = 0
category_fit_count = 0

# ------------------------------------------------------------
# 1. Verify data separation
# ------------------------------------------------------------

seed_test_df = (
    final_test_df
    .sort_values(IP_KEYS)
    .reset_index(drop=True)
    .copy()
)

seed_labels = seed_test_df["category"].to_numpy()
seed_n = len(seed_test_df)

development_sources = set(
    ai_split_df.loc[
        ai_split_df["split"].ne("test"),
        "source_id"
    ]
)

assert seed_n == 1096

assert development_sources.isdisjoint(
    set(seed_test_df["source_id"])
)

assert not seed_test_df.duplicated(IP_KEYS).any()

print("Test separation: PASSED")

# ------------------------------------------------------------
# 2. Restore compact test features
# ------------------------------------------------------------

seed_rgb_images = []
seed_feature_records = []

for path in seed_test_df["image_path"]:

    with Image.open(path) as image:
        rgb = np.asarray(
            image.convert("RGB")
        ).copy()

    seed_rgb_images.append(rgb)

    seed_feature_records.append(
        aso_extract_features(rgb)
    )

seed_X = np.vstack(seed_feature_records)

assert seed_X.shape == (seed_n, 9)
assert np.isfinite(seed_X).all()

print("Compact test features:", seed_X.shape)

# ------------------------------------------------------------
# 3. Evaluation helpers
# ------------------------------------------------------------

def seed_calculate_metrics(labels, predictions):

    return {
        "accuracy": accuracy_score(
            labels,
            predictions
        ),

        "macro_f1": f1_score(
            labels,
            predictions,
            labels=seed_categories,
            average="macro",
            zero_division=0
        ),

        "false_clock": int(
            np.sum(
                (predictions == "clock")
                & (labels != "clock")
            )
        ),

        "false_knife": int(
            np.sum(
                (predictions == "knife")
                & (labels != "knife")
            )
        )
    }


def seed_mean_predict(probabilities):

    scores = (
        probabilities.astype(np.float64)
        @ AI_MAPPING_MATRIX
    )

    ranking = np.flip(
        np.argsort(scores, axis=1),
        axis=1
    )

    return seed_categories[ranking[:, 0]]


def seed_inference(model, transform, images):

    outputs = []

    for start in range(
        0, len(images), SEED_BATCH_SIZE
    ):

        batch_images = images[
            start:start + SEED_BATCH_SIZE
        ]

        batch = torch.stack([
            transform(Image.fromarray(rgb))
            for rgb in batch_images
        ]).to(AI_DEVICE)

        with torch.inference_mode():

            logits = model(batch)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

        outputs.append(
            probabilities.cpu().numpy()
        )

        del batch, logits, probabilities

    return np.concatenate(outputs, axis=0)


def seed_save_predictions(
    model_name,
    seed,
    method,
    predictions,
    filter_indices
):

    frame = seed_test_df[
        IP_KEYS + ["split"]
    ].copy()

    frame["model"] = model_name
    frame["seed"] = seed
    frame["method"] = method

    frame["selected_filter"] = [
        ASO_FILTER_NAMES[index]
        for index in filter_indices
    ]

    frame["predicted_category"] = predictions

    frame["correct"] = (
        predictions == seed_labels
    )

    seed_prediction_records.append(frame)

    metrics = seed_calculate_metrics(
        seed_labels,
        predictions
    )

    seed_records.append({
        "model": model_name,
        "seed": seed,
        "method": method,
        **metrics
    })


# ------------------------------------------------------------
# 4. Load previously recorded final predictions
# ------------------------------------------------------------

previous_final_predictions = pd.read_parquet(
    FINAL_DIR / "final_predictions.parquet"
)

previous_final_summary = pd.read_csv(
    FINAL_DIR / "final_summary.csv"
)

assert len(previous_final_predictions) == 27400

# ------------------------------------------------------------
# 5. Evaluate five models independently
# ------------------------------------------------------------

for model_name in FINAL_MODELS:

    print("\n" + "=" * 65)
    print("MODEL:", model_name)
    print("=" * 65)

    model_dir = (
        AI_PREDICTION_DIR / model_name
    )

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
    ].isin(
        ["val", "validation"]
    ).to_numpy()

    assert train_mask.sum() == 5160
    assert val_mask.sum() == 1104

    model_index_frame = model_predictions[
        IP_KEYS + ["split"]
    ].copy()

    model_index_frame["probability_index"] = (
        np.arange(len(model_predictions))
    )

    aligned_test = seed_test_df[
        IP_KEYS + ["split"]
    ].merge(
        model_index_frame,
        on=IP_KEYS + ["split"],
        how="left",
        validate="one_to_one"
    )

    assert len(aligned_test) == seed_n

    assert aligned_test[
        "probability_index"
    ].notna().all()

    test_indices = aligned_test[
        "probability_index"
    ].to_numpy(dtype=int)

    with np.load(
        model_dir / "model_outputs.npz"
    ) as outputs:

        all_probabilities = outputs[
            "probabilities"
        ]

        train_probs = all_probabilities[
            train_mask
        ]

        val_probs = all_probabilities[
            val_mask
        ]

        original_probs = all_probabilities[
            test_indices
        ]

    del all_probabilities

    # --------------------------------------------------------
    # 5.1 Verify original baseline
    # --------------------------------------------------------

    baseline_predictions = seed_mean_predict(
        original_probs
    )

    recorded_baseline = (
        previous_final_predictions.loc[
            previous_final_predictions[
                "model"
            ].eq(model_name)
            & previous_final_predictions[
                "method"
            ].eq("Baseline")
        ]
        .sort_values(IP_KEYS)
        .reset_index(drop=True)
    )

    np.testing.assert_array_equal(
        baseline_predictions,
        recorded_baseline[
            "predicted_category"
        ].to_numpy()
    )

    print("Baseline reproduction: PASSED")

    # --------------------------------------------------------
    # 5.2 Fit independent category parameters
    # --------------------------------------------------------

    config = final_category_configs[model_name]

    optimization_config = {
        key: float(config[key])
        for key in ["lambda", "beta", "gamma"]
    }

    train_sums = calibration_category_sums(
        train_probs
    )

    train_indices = np.array([
        seed_category_index[label]
        for label in model_predictions.loc[
            train_mask, "category"
        ]
    ])

    train_data = ba_prepare_training(
        train_sums,
        train_indices
    )

    seed_parameters = []

    for seed in SEEDS:

        result, history = ba_fit(
            train_data,
            optimization_config,
            seed
        )

        assert result.success, (
            f"Optimization failed: "
            f"{model_name}, seed={seed}"
        )

        seed_parameters.append(
            result.x.copy()
        )

        category_fit_count += 1

        for iteration, loss in enumerate(history):

            seed_convergence_records.append({
                "model": model_name,
                "seed": seed,
                "iteration": iteration,
                "loss": loss
            })

        print(
            f"Category seed {seed}: PASSED"
        )

    seed_parameters = np.stack(
        seed_parameters
    )

    mean_parameters = seed_parameters.mean(
        axis=0
    )

    # Verify previous validation performance.

    val_labels = model_predictions.loc[
        val_mask, "category"
    ].to_numpy()

    val_predictions = calibration_predict(
        calibration_category_sums(val_probs),
        mean_parameters,
        adaptive=True
    )

    val_metrics = seed_calculate_metrics(
        val_labels,
        val_predictions
    )

    np.testing.assert_allclose(
        val_metrics["accuracy"],
        config["validation_accuracy"],
        atol=1e-10,
        rtol=0
    )

    np.testing.assert_allclose(
        val_metrics["macro_f1"],
        config["validation_macro_f1"],
        atol=1e-10,
        rtol=0
    )

    print("Validation reproduction: PASSED")

    np.savez_compressed(
        SEED_PARAMETER_DIR
        / f"{model_name}_seed_parameters.npz",

        parameters=seed_parameters,
        seeds=np.asarray(SEEDS),
        config_id=config["config_id"]
    )

    # --------------------------------------------------------
    # 5.3 Independent adaptive filter selection
    # --------------------------------------------------------

    utilities = np.stack([
        selector.predict(seed_X)
        for selector in final_selectors[
            model_name
        ]
    ])

    assert utilities.shape == (
        3,
        seed_n,
        len(ASO_FILTER_NAMES)
    )

    selected_indices = np.argmax(
        utilities,
        axis=2
    )

    ensemble_indices = np.argmax(
        utilities.mean(axis=0),
        axis=1
    )

    fixed_index = ASO_FILTER_NAMES.index(
        final_spectral_configs[
            model_name
        ]["best_fixed_filter"]
    )

    # Verify previous ensemble filter decisions.

    recorded_adaptive = (
        previous_final_predictions.loc[
            previous_final_predictions[
                "model"
            ].eq(model_name)
            & previous_final_predictions[
                "method"
            ].eq("Adaptive Spectral")
        ]
        .sort_values(IP_KEYS)
        .reset_index(drop=True)
    )

    np.testing.assert_array_equal(
        np.asarray(ASO_FILTER_NAMES)[
            ensemble_indices
        ],

        recorded_adaptive[
            "selected_filter"
        ].to_numpy()
    )

    print("Filter selection reproduction: PASSED")

    # --------------------------------------------------------
    # 5.4 Determine required image/filter pairs
    # --------------------------------------------------------

    required_pairs = sorted({
        (image_index, int(filter_index))

        for selection in [
            *selected_indices,
            ensemble_indices,
            np.full(seed_n, fixed_index)
        ]

        for image_index, filter_index
        in enumerate(selection)

        if filter_index != 0
    })

    print(
        "Required filtered predictions:",
        len(required_pairs)
    )

    # Cache original and filtered probabilities.

    probability_cache = {
        (image_index, 0):
        original_probs[image_index]

        for image_index in range(seed_n)
    }

    model, transform = load_ai_model(
        model_name
    )

    # --------------------------------------------------------
    # 5.5 Inference with resumable checkpoints
    # --------------------------------------------------------

    for filter_index in range(
        1, len(ASO_FILTER_NAMES)
    ):

        filter_name = ASO_FILTER_NAMES[
            filter_index
        ]

        image_indices = np.array([
            image_index

            for image_index, index
            in required_pairs

            if index == filter_index

        ], dtype=int)

        if len(image_indices) == 0:
            continue

        cache_path = (
            SEED_CACHE_DIR
            / f"{model_name}_{filter_name}.npz"
        )

        cached_indices = np.empty(
            0, dtype=int
        )

        cached_probs = np.empty(
            (0, 1000), dtype=np.float32
        )

        if cache_path.exists():

            with np.load(cache_path) as saved:

                cached_indices = saved[
                    "image_indices"
                ]

                cached_probs = saved[
                    "probabilities"
                ]

                np.testing.assert_array_equal(
                    saved["image_keys"],

                    seed_test_df[
                        IP_KEYS
                    ].astype(str).to_numpy(
                        dtype=str
                    )
                )

                np.testing.assert_allclose(
                    saved["filter_weights"],
                    ASO_FILTERS[filter_name]
                )

            assert cached_probs.shape == (
                len(cached_indices), 1000
            )

            assert np.isfinite(
                cached_probs
            ).all()

        existing_indices = set(
            cached_indices.tolist()
        )

        missing_indices = [
            index
            for index in image_indices
            if index not in existing_indices
        ]

        if missing_indices:

            filtered_images = []

            for image_index in missing_indices:

                spectrum, bands = aso_fourier(
                    seed_rgb_images[image_index]
                )

                filtered, _ = aso_apply_filter(
                    spectrum,
                    bands,
                    ASO_FILTERS[filter_name]
                )

                filtered_images.append(filtered)

            new_probs = seed_inference(
                model,
                transform,
                filtered_images
            )

            new_gpu_predictions += len(
                missing_indices
            )

            cached_indices = np.concatenate([
                cached_indices,
                np.asarray(missing_indices)
            ])

            cached_probs = np.concatenate([
                cached_probs,
                new_probs
            ], axis=0)

            temp_path = cache_path.with_name(
                cache_path.stem + "_tmp.npz"
            )

            np.savez_compressed(
                temp_path,

                image_indices=cached_indices,
                probabilities=cached_probs,

                image_keys=seed_test_df[
                    IP_KEYS
                ].astype(str).to_numpy(
                    dtype=str
                ),

                filter_weights=np.asarray(
                    ASO_FILTERS[filter_name]
                )
            )

            temp_path.replace(cache_path)

            del filtered_images, new_probs

        assert np.isfinite(cached_probs).all()

        np.testing.assert_allclose(
            cached_probs.sum(axis=1),
            1.0,
            atol=1e-5
        )

        for index, probabilities in zip(
            cached_indices,
            cached_probs
        ):

            probability_cache[
                (int(index), filter_index)
            ] = probabilities

        print(
            filter_name,
            "| Required:", len(image_indices),
            "| New:", len(missing_indices)
        )

    del model, transform

    gc.collect()
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # 5.6 Probability selection helper
    # --------------------------------------------------------

    def collect_probabilities(indices):

        return np.stack([
            probability_cache[
                (image_index, int(filter_index))
            ]

            for image_index, filter_index
            in enumerate(indices)
        ])

    # --------------------------------------------------------
    # 5.7 Verify original ensemble hybrid predictions
    # --------------------------------------------------------

    ensemble_probs = collect_probabilities(
        ensemble_indices
    )

    ensemble_predictions = calibration_predict(
        calibration_category_sums(
            ensemble_probs
        ),
        mean_parameters,
        adaptive=True
    )

    recorded_hybrid = (
        previous_final_predictions.loc[
            previous_final_predictions[
                "model"
            ].eq(model_name)
            & previous_final_predictions[
                "method"
            ].eq("Hybrid")
        ]
        .sort_values(IP_KEYS)
        .reset_index(drop=True)
    )

    np.testing.assert_array_equal(
        ensemble_predictions,

        recorded_hybrid[
            "predicted_category"
        ].to_numpy()
    )

    print("Original hybrid reproduction: PASSED")

    seed_validation_records.append({
        "model": model_name,
        "baseline_reproduced": True,
        "validation_reproduced": True,
        "filter_selection_reproduced": True,
        "hybrid_reproduced": True
    })

    # --------------------------------------------------------
    # 5.8 Evaluate each seed separately
    # --------------------------------------------------------

    original_sums = calibration_category_sums(
        original_probs
    )

    fixed_indices = np.full(
        seed_n,
        fixed_index,
        dtype=int
    )

    fixed_probs = collect_probabilities(
        fixed_indices
    )

    fixed_predictions = seed_mean_predict(
        fixed_probs
    )

    original_indices = np.zeros(
        seed_n,
        dtype=int
    )

    for seed_index, seed in enumerate(SEEDS):

        parameters = seed_parameters[
            seed_index
        ]

        adaptive_indices = selected_indices[
            seed_index
        ]

        adaptive_probs = collect_probabilities(
            adaptive_indices
        )

        category_predictions = (
            calibration_predict(
                original_sums,
                parameters,
                adaptive=True
            )
        )

        adaptive_predictions = (
            seed_mean_predict(
                adaptive_probs
            )
        )

        hybrid_predictions = (
            calibration_predict(
                calibration_category_sums(
                    adaptive_probs
                ),
                parameters,
                adaptive=True
            )
        )

        method_results = [
            (
                "Baseline",
                baseline_predictions,
                original_indices
            ),
            (
                "Category",
                category_predictions,
                original_indices
            ),
            (
                "Fixed Spectral",
                fixed_predictions,
                fixed_indices
            ),
            (
                "Adaptive Spectral",
                adaptive_predictions,
                adaptive_indices
            ),
            (
                "Hybrid",
                hybrid_predictions,
                adaptive_indices
            )
        ]

        for method, predictions, indices in (
            method_results
        ):

            seed_save_predictions(
                model_name,
                seed,
                method,
                predictions,
                indices
            )

        metrics = seed_calculate_metrics(
            seed_labels,
            hybrid_predictions
        )

        print(
            f"Seed {seed}"
            f" | Hybrid accuracy: "
            f"{metrics['accuracy'] * 100:.2f}%"
            f" | Macro F1: "
            f"{metrics['macro_f1']:.4f}"
        )

    del probability_cache
    del train_data, train_probs, val_probs

    gc.collect()

# ------------------------------------------------------------
# 6. Build final seed-level results
# ------------------------------------------------------------

seed_results_df = pd.DataFrame(
    seed_records
)

seed_predictions_df = pd.concat(
    seed_prediction_records,
    ignore_index=True
)

seed_convergence_df = pd.DataFrame(
    seed_convergence_records
)

seed_validation_df = pd.DataFrame(
    seed_validation_records
)

assert len(seed_results_df) == 75

assert len(seed_predictions_df) == (
    5 * 5 * 3 * 1096
)

assert category_fit_count == 15

assert len(seed_validation_df) == 5

assert not seed_predictions_df.duplicated(
    IP_KEYS + ["model", "method", "seed"]
).any()

# ------------------------------------------------------------
# 7. Calculate mean and sample standard deviation
# ------------------------------------------------------------

seed_summary_df = (
    seed_results_df
    .groupby(
        ["model", "method"],
        sort=False
    )
    .agg(
        runs=("seed", "count"),

        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),

        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),

        false_clock_mean=("false_clock", "mean"),
        false_clock_std=("false_clock", "std"),

        false_knife_mean=("false_knife", "mean"),
        false_knife_std=("false_knife", "std")
    )
    .reset_index()
)

assert len(seed_summary_df) == 25

assert seed_summary_df[
    "runs"
].eq(3).all()

seed_summary_df["accuracy_mean_pct"] = (
    seed_summary_df["accuracy_mean"] * 100
)

seed_summary_df["accuracy_std_pp"] = (
    seed_summary_df["accuracy_std"] * 100
)

# ------------------------------------------------------------
# 8. Compare hybrid and baseline
# ------------------------------------------------------------

seed_hybrid_df = seed_results_df.loc[
    seed_results_df["method"].eq("Hybrid")
].copy()

seed_baseline_df = seed_results_df.loc[
    seed_results_df["method"].eq("Baseline")
][[
    "model",
    "seed",
    "accuracy",
    "macro_f1"
]].rename(columns={
    "accuracy": "baseline_accuracy",
    "macro_f1": "baseline_macro_f1"
})

seed_gain_df = seed_hybrid_df.merge(
    seed_baseline_df,
    on=["model", "seed"],
    validate="one_to_one"
)

seed_gain_df["accuracy_gain_pp"] = (
    seed_gain_df["accuracy"]
    - seed_gain_df["baseline_accuracy"]
) * 100

seed_gain_df["macro_f1_gain"] = (
    seed_gain_df["macro_f1"]
    - seed_gain_df["baseline_macro_f1"]
)

# ------------------------------------------------------------
# 9. Report-ready tables
# ------------------------------------------------------------

seed_report_df = seed_summary_df.copy()

seed_report_df["Accuracy (%) — Mean ± Std"] = (
    seed_report_df.apply(
        lambda row:
        f"{row['accuracy_mean_pct']:.2f}"
        f" ± {row['accuracy_std_pp']:.2f}",
        axis=1
    )
)

seed_report_df["Macro F1 — Mean ± Std"] = (
    seed_report_df.apply(
        lambda row:
        f"{row['macro_f1_mean']:.4f}"
        f" ± {row['macro_f1_std']:.4f}",
        axis=1
    )
)

print("\nALL METHODS — THREE-SEED RESULTS")

display(
    seed_report_df[[
        "model",
        "method",
        "runs",
        "Accuracy (%) — Mean ± Std",
        "Macro F1 — Mean ± Std"
    ]]
)

print("\nHYBRID — INDIVIDUAL SEED RESULTS")

display(
    seed_hybrid_df.pivot(
        index="model",
        columns="seed",
        values="accuracy"
    ).mul(100).round(3)
)

print("\nHYBRID — FINAL SUMMARY")

display(
    seed_report_df.loc[
        seed_report_df["method"].eq("Hybrid"),
        [
            "model",
            "Accuracy (%) — Mean ± Std",
            "Macro F1 — Mean ± Std"
        ]
    ]
)

# ------------------------------------------------------------
# 10. Visualization
# ------------------------------------------------------------

method_order = [
    "Baseline",
    "Category",
    "Fixed Spectral",
    "Adaptive Spectral",
    "Hybrid"
]

model_names = {
    "resnet50": "ResNet50",
    "efficientnet_b0": "EfficientNet-B0",
    "convnext_tiny": "ConvNeXt-Tiny",
    "vit_b_16": "ViT-B/16",
    "swin_t": "Swin-T"
}

x = np.arange(len(FINAL_MODELS))
width = 0.15

fig, ax = plt.subplots(
    figsize=(14, 6)
)

for index, method in enumerate(method_order):

    frame = (
        seed_summary_df.loc[
            seed_summary_df["method"].eq(method)
        ]
        .set_index("model")
        .loc[FINAL_MODELS]
    )

    ax.bar(
        x + (index - 2) * width,

        frame["accuracy_mean_pct"],

        width=width,

        yerr=frame["accuracy_std_pp"],

        capsize=3,

        label=method
    )

ax.set_xticks(x)

ax.set_xticklabels([
    model_names[model]
    for model in FINAL_MODELS
])

ax.set_ylabel("Accuracy (%)")

ax.set_title(
    "Three-Seed Test Performance "
    "(Mean ± Sample Std)"
)

ax.legend()
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

fig.savefig(
    SEED_FIGURE_DIR
    / "001_three_seed_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# Hybrid gains

fig, ax = plt.subplots(
    figsize=(11, 5)
)

for index, model_name in enumerate(
    FINAL_MODELS
):

    frame = seed_gain_df.loc[
        seed_gain_df["model"].eq(model_name)
    ]

    gains = frame["accuracy_gain_pp"]

    ax.scatter(
        np.full(len(gains), index),
        gains,
        s=55,
        alpha=0.7
    )

    ax.errorbar(
        index,
        gains.mean(),
        yerr=gains.std(ddof=1),
        fmt="D",
        capsize=6,
        color="black"
    )

ax.axhline(
    0,
    linestyle="--",
    color="gray"
)

ax.set_xticks(
    np.arange(len(FINAL_MODELS))
)

ax.set_xticklabels([
    model_names[model]
    for model in FINAL_MODELS
])

ax.set_ylabel(
    "Accuracy gain (percentage points)"
)

ax.set_title(
    "Hybrid Improvement Across Three Seeds"
)

ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

fig.savefig(
    SEED_FIGURE_DIR
    / "002_three_seed_hybrid_gains.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 11. Save supplementary experiment results
# ------------------------------------------------------------

seed_results_df.to_csv(
    SEED_RESULTS_DIR / "individual_seed_results.csv",
    index=False
)

seed_summary_df.to_csv(
    SEED_RESULTS_DIR / "seed_summary.csv",
    index=False
)

seed_report_df.to_csv(
    SEED_RESULTS_DIR / "report_ready_results.csv",
    index=False
)

seed_gain_df.to_csv(
    SEED_RESULTS_DIR / "hybrid_seed_gains.csv",
    index=False
)

seed_convergence_df.to_csv(
    SEED_RESULTS_DIR / "convergence_history.csv",
    index=False
)

seed_validation_df.to_csv(
    SEED_RESULTS_DIR / "reproduction_checks.csv",
    index=False
)

seed_predictions_df.to_parquet(
    SEED_RESULTS_DIR / "seed_predictions.parquet",
    index=False
)

# ------------------------------------------------------------
# 12. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("THREE-SEED EVALUATION COMPLETED")
print("=" * 65)

print("Models:", len(FINAL_MODELS))
print("Seeds:", SEEDS)
print("Methods:", len(method_order))
print("Test images:", seed_n)

print(
    "Independent category fits:",
    category_fit_count
)

print("Restored RF selectors: 15")
print("Deep model retraining: 0")
print("New GPU predictions:", new_gpu_predictions)

print(
    "Seed-level evaluations:",
    len(seed_results_df)
)

print(
    "Image-level predictions:",
    len(seed_predictions_df)
)

print(
    "Mean ± std combinations:",
    len(seed_summary_df)
)

print("Reproduction checks: 5/5 models")
print("New hyperparameter searches: 0")
print("Previous final results modified: 0")

print(
    "Elapsed seconds:",
    round(time.perf_counter() - seed_start, 2)
)

print("\nResults saved to:", SEED_RESULTS_DIR)
