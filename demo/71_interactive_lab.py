# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 343
# ============================================================
# VISUALLIMIT DEMO — DATA PREPARATION
# ============================================================

from pathlib import Path
from PIL import Image

import numpy as np
import pandas as pd
import json
import random

# ------------------------------------------------------------
# 1. Project paths
# ------------------------------------------------------------

PROJECT_DIR = Path(
    str(__import__("os").environ.get("VISUALLIMIT_PROJECT_DIR", "/content/drive/MyDrive/VisualLimit"))
)

FINAL_DIR = PROJECT_DIR / "final_evaluation"

DEMO_DIR = PROJECT_DIR / "demo"
DEMO_DIR.mkdir(parents=True, exist_ok=True)

DEMO_KEYS = [
    "dataset",
    "source_id",
    "condition_normalized",
    "category",
    "split"
]

# ------------------------------------------------------------
# 2. Display names
# ------------------------------------------------------------

DEMO_MODELS = {
    "resnet50": "ResNet50",
    "efficientnet_b0": "EfficientNet-B0",
    "convnext_tiny": "ConvNeXt-Tiny",
    "vit_b_16": "ViT-B/16",
    "swin_t": "Swin-T"
}

DEMO_CATEGORIES = {
    "airplane": "Uçak",
    "bear": "Ayı",
    "bicycle": "Bisiklet",
    "bird": "Kuş",
    "boat": "Tekne",
    "bottle": "Şişe",
    "car": "Araba",
    "cat": "Kedi",
    "chair": "Sandalye",
    "clock": "Saat",
    "dog": "Köpek",
    "elephant": "Fil",
    "keyboard": "Klavye",
    "knife": "Bıçak",
    "oven": "Fırın",
    "truck": "Kamyon"
}

DEMO_DATASETS = {
    "contrast": "Kontrast kaybı",
    "low-pass": "Bulanıklaştırma",
    "high-pass": "Yüksek geçiren filtre",
    "uniform-noise": "Uniform gürültü",
    "phase-scrambling": "Faz bozulması",
    "power-equalisation": "Spektral güç eşitleme"
}

DEMO_METHODS = {
    "Baseline": "Temel model",
    "Category": "Kategori optimizasyonu",
    "Fixed Spectral": "Sabit spektral optimizasyon",
    "Adaptive Spectral": "Adaptif spektral optimizasyon",
    "Hybrid": "Hibrit optimizasyon"
}

DEMO_FILTER_NAMES = {
    "original": "Müdahale yok",
    "mild_denoising": "Hafif gürültü azaltma",
    "strong_denoising": "Güçlü gürültü azaltma",
    "structure_enhancement": "Yapısal güçlendirme",
    "detail_enhancement": "Detay güçlendirme",
    "balanced_enhancement": "Dengeli güçlendirme",
    "contrast_enhancement": "Kontrast güçlendirme"
}

DEMO_CONDITIONS = {
    "contrast": [
        "c100", "c50", "c30", "c15",
        "c10", "c05", "c03", "c01"
    ],
    "low-pass": [
        "0", "1", "3", "5",
        "7", "10", "15", "40"
    ],
    "high-pass": [
        "inf", "3", "1.5", "1",
        "0.7", "0.55", "0.45", "0.4"
    ],
    "uniform-noise": [
        "0", "0.03", "0.05", "0.1",
        "0.2", "0.35", "0.6", "0.9"
    ],
    "phase-scrambling": [
        "0", "30", "60", "90",
        "120", "150", "180"
    ],
    "power-equalisation": [
        "0", "pow"
    ]
}

# ------------------------------------------------------------
# 3. Restore saved experiment results
# ------------------------------------------------------------

demo_predictions = pd.read_parquet(
    FINAL_DIR / "final_predictions.parquet"
)

demo_human = pd.read_parquet(
    FINAL_DIR / "human_test_reference.parquet"
)

demo_split = pd.read_parquet(
    PROJECT_DIR
    / "ai_evaluation"
    / "checkpoints"
    / "ai_split.parquet"
)

demo_summary = pd.read_csv(
    FINAL_DIR / "final_summary.csv"
)

demo_dataset_results = pd.read_csv(
    FINAL_DIR / "dataset_results.csv"
)

demo_test = demo_split.loc[
    demo_split["split"].eq("test")
].copy()

# ------------------------------------------------------------
# 4. Normalize experiment identifiers
# ------------------------------------------------------------

for frame in [
    demo_predictions,
    demo_human,
    demo_test
]:
    for column in DEMO_KEYS:
        frame[column] = (
            frame[column].astype(str)
        )

# ------------------------------------------------------------
# 5. Validate saved experiment data
# ------------------------------------------------------------

assert len(demo_test) == 1096

assert len(demo_predictions) == 27400

assert len(demo_human) == 1096

assert not demo_test.duplicated(
    DEMO_KEYS
).any()

assert not demo_predictions.duplicated(
    DEMO_KEYS + ["model", "method"]
).any()

assert set(demo_predictions["model"]) == set(
    DEMO_MODELS
)

assert set(demo_predictions["method"]) == set(
    DEMO_METHODS
)

assert demo_predictions["split"].eq("test").all()

assert demo_human["split"].eq("test").all()

# ------------------------------------------------------------
# 6. Create the image catalogue
# ------------------------------------------------------------

demo_images = demo_test[
    DEMO_KEYS + ["image_path"]
].merge(
    demo_human[
        DEMO_KEYS + [
            "human_accuracy",
            "human_trials",
            "correct_responses"
        ]
    ],
    on=DEMO_KEYS,
    how="inner",
    validate="one_to_one"
)

demo_images = (
    demo_images
    .sort_values(DEMO_KEYS)
    .reset_index(drop=True)
)

demo_images.insert(
    0,
    "demo_id",
    np.arange(len(demo_images))
)

assert len(demo_images) == 1096

demo_predictions = demo_predictions.merge(
    demo_images[
        DEMO_KEYS + ["demo_id"]
    ],
    on=DEMO_KEYS,
    how="inner",
    validate="many_to_one"
)

assert len(demo_predictions) == 27400

assert (
    demo_predictions
    .groupby("demo_id")
    .size()
    .eq(25)
    .all()
)

# ------------------------------------------------------------
# 7. Verify image availability
# ------------------------------------------------------------

demo_images["file_exists"] = (
    demo_images["image_path"]
    .map(lambda path: Path(path).is_file())
)

missing_images = demo_images.loc[
    ~demo_images["file_exists"]
]

assert missing_images.empty, (
    f"Missing images: {len(missing_images)}"
)

# ------------------------------------------------------------
# 8. Prepare image-level model comparisons
# ------------------------------------------------------------

demo_baseline = (
    demo_predictions.loc[
        demo_predictions["method"].eq("Baseline")
    ][[
        "demo_id",
        "model",
        "correct",
        "predicted_category"
    ]]
    .rename(columns={
        "correct": "baseline_correct",
        "predicted_category": "baseline_prediction"
    })
)

demo_hybrid = (
    demo_predictions.loc[
        demo_predictions["method"].eq("Hybrid")
    ][[
        "demo_id",
        "model",
        "correct",
        "predicted_category",
        "selected_filter"
    ]]
    .rename(columns={
        "correct": "hybrid_correct",
        "predicted_category": "hybrid_prediction"
    })
)

demo_comparison = demo_baseline.merge(
    demo_hybrid,
    on=["demo_id", "model"],
    validate="one_to_one"
)

demo_comparison["corrected_error"] = (
    ~demo_comparison["baseline_correct"]
    & demo_comparison["hybrid_correct"]
)

demo_comparison["new_error"] = (
    demo_comparison["baseline_correct"]
    & ~demo_comparison["hybrid_correct"]
)

demo_comparison["persistent_error"] = (
    ~demo_comparison["baseline_correct"]
    & ~demo_comparison["hybrid_correct"]
)

# ------------------------------------------------------------
# 9. Calculate image-level statistics
# ------------------------------------------------------------

demo_image_stats = (
    demo_comparison
    .groupby("demo_id")
    .agg(
        baseline_correct_models=(
            "baseline_correct", "sum"
        ),
        hybrid_correct_models=(
            "hybrid_correct", "sum"
        ),
        corrected_models=(
            "corrected_error", "sum"
        ),
        new_error_models=(
            "new_error", "sum"
        ),
        persistent_error_models=(
            "persistent_error", "sum"
        )
    )
    .reset_index()
)

demo_images = demo_images.merge(
    demo_image_stats,
    on="demo_id",
    validate="one_to_one"
)

demo_images["baseline_accuracy"] = (
    demo_images["baseline_correct_models"] / 5
)

demo_images["hybrid_accuracy"] = (
    demo_images["hybrid_correct_models"] / 5
)

demo_images["net_model_gain"] = (
    demo_images["hybrid_correct_models"]
    - demo_images["baseline_correct_models"]
)

# ------------------------------------------------------------
# 10. Create guided experiment scenarios
# ------------------------------------------------------------

DEMO_SCENARIOS = {
    "Serbest deney":
        demo_images["demo_id"].tolist(),

    "İnsan üstünlüğü":
        demo_images.loc[
            (demo_images["human_accuracy"] >= 0.75)
            & (
                demo_images[
                    "baseline_correct_models"
                ] <= 1
            ),
            "demo_id"
        ].tolist(),

    "Yapay zekâ üstünlüğü":
        demo_images.loc[
            (demo_images["human_accuracy"] <= 0.25)
            & (
                demo_images[
                    "baseline_correct_models"
                ] >= 4
            ),
            "demo_id"
        ].tolist(),

    "Başarılı optimizasyon":
        demo_images.loc[
            demo_images["net_model_gain"] > 0,
            "demo_id"
        ].tolist(),

    "Başarısız optimizasyon":
        demo_images.loc[
            demo_images["net_model_gain"] < 0,
            "demo_id"
        ].tolist()
}

# ------------------------------------------------------------
# 11. Create condition coverage table
# ------------------------------------------------------------

demo_coverage = (
    demo_images
    .groupby([
        "dataset",
        "condition_normalized"
    ])
    .size()
    .reset_index(name="images")
)

assert len(demo_coverage) == 41

demo_scenario_summary = pd.DataFrame([
    {
        "scenario": name,
        "available_images": len(ids)
    }
    for name, ids in DEMO_SCENARIOS.items()
])

# ------------------------------------------------------------
# 12. Save lightweight demo files
# ------------------------------------------------------------

demo_images.to_parquet(
    DEMO_DIR / "image_catalogue.parquet",
    index=False
)

demo_predictions.to_parquet(
    DEMO_DIR / "model_predictions.parquet",
    index=False
)

demo_comparison.to_parquet(
    DEMO_DIR / "model_comparison.parquet",
    index=False
)

demo_coverage.to_csv(
    DEMO_DIR / "condition_coverage.csv",
    index=False
)

demo_scenario_summary.to_csv(
    DEMO_DIR / "scenario_summary.csv",
    index=False
)

with open(
    DEMO_DIR / "scenarios.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        {
            name: [int(i) for i in ids]
            for name, ids in DEMO_SCENARIOS.items()
        },
        file,
        ensure_ascii=False,
        indent=2
    )

# ------------------------------------------------------------
# 13. Final consistency checks
# ------------------------------------------------------------

assert (
    demo_comparison["corrected_error"].sum()
    == 198
)

assert (
    demo_comparison["new_error"].sum()
    == 88
)

assert (
    demo_images["net_model_gain"].sum()
    == 110
)

assert (
    demo_images["human_trials"].sum()
    == 4384
)

assert (
    demo_images["correct_responses"].sum()
    == 2581
)

# ------------------------------------------------------------
# 14. Display preparation results
# ------------------------------------------------------------

print("=" * 60)
print("VISUALLIMIT DEMO DATA READY")
print("=" * 60)

print("Available images:", len(demo_images))

print(
    "Unique source images:",
    demo_images["source_id"].nunique()
)

print(
    "Distortion types:",
    demo_images["dataset"].nunique()
)

print(
    "Experimental conditions:",
    len(demo_coverage)
)

print(
    "Object categories:",
    demo_images["category"].nunique()
)

print("AI models:", len(DEMO_MODELS))

print("Evaluation methods:", len(DEMO_METHODS))

print(
    "Saved prediction records:",
    len(demo_predictions)
)

print(
    "Human responses:",
    demo_images["human_trials"].sum()
)

print("Missing images:", len(missing_images))
print("New GPU predictions: 0")
print("New model training: 0")
print("Previous results modified: 0")

print("\nGUIDED EXPERIMENT SCENARIOS")

display(demo_scenario_summary)

print("\nCONDITION COVERAGE")

display(demo_coverage)

print("\nDemo files saved to:", DEMO_DIR)

# %% Original notebook cell 344
# Gradio installation is handled by requirements.txt.

# %% Original notebook cell 345
# ============================================================
# VISUALLIMIT — LIVE EXPERIMENT ENGINE
# ============================================================

import numpy as np
import pandas as pd
import torch
import gradio as gr
import random
import hashlib
import gc
import joblib

from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter

# ------------------------------------------------------------
# 1. Reference image catalogue
# ------------------------------------------------------------

LIVE_REFERENCE_CONDITIONS = {
    "contrast": "c100",
    "low-pass": "0",
    "high-pass": "inf",
    "uniform-noise": "0",
    "phase-scrambling": "0",
    "power-equalisation": "0"
}

reference_mask = demo_images.apply(
    lambda row:
    str(row["condition_normalized"])
    == LIVE_REFERENCE_CONDITIONS[row["dataset"]],
    axis=1
)

live_images = (
    demo_images.loc[reference_mask]
    .copy()
    .reset_index(drop=True)
)

assert len(live_images) == 202

assert live_images["image_path"].map(
    lambda path: Path(path).is_file()
).all()

LIVE_IMAGE_COUNT = len(live_images)

LIVE_DISTORTIONS = {
    "contrast": "Kontrast kaybı",
    "low-pass": "Bulanıklaştırma",
    "high-pass": "Düşük frekans kaybı",
    "uniform-noise": "Uniform gürültü",
    "phase-scrambling": "Faz bozulması",
    "power-equalisation": "Spektral güç eşitleme"
}

LIVE_MODELS = list(DEMO_MODELS)

LIVE_CATEGORY_OPTIONS = [
    (label, key)
    for key, label in DEMO_CATEGORIES.items()
]

LIVE_DISTORTION_OPTIONS = [
    (label, key)
    for key, label in LIVE_DISTORTIONS.items()
]

# ------------------------------------------------------------
# 2. Restore frozen optimization parameters
# ------------------------------------------------------------

LIVE_PARAMETERS = {}

for model_name in LIVE_MODELS:

    parameter_path = (
        FINAL_DIR
        / "parameters"
        / f"{model_name}_category.npz"
    )

    with np.load(parameter_path) as file:

        LIVE_PARAMETERS[model_name] = (
            file["parameters"].copy()
        )

    assert LIVE_PARAMETERS[model_name].shape == (33,)

LIVE_SELECTORS = {
    model_name: joblib.load(
        ASO_MODEL_DIR / f"{model_name}.joblib"
    )
    for model_name in LIVE_MODELS
}

assert all(
    len(selectors) == 3
    for selectors in LIVE_SELECTORS.values()
)

# ------------------------------------------------------------
# 3. Reference image loader
# ------------------------------------------------------------

def live_load_reference(index):

    path = live_images.iloc[int(index)]["image_path"]

    with Image.open(path) as image:

        return np.asarray(
            image.convert("RGB")
        ).copy()


# ------------------------------------------------------------
# 4. Interactive distortion generation
# ------------------------------------------------------------

def live_distort(rgb, distortion, severity, seed=42):

    strength = float(severity) / 100.0

    if strength == 0:
        return rgb.copy()

    x = rgb.astype(np.float64) / 255.0

    rng = np.random.default_rng(seed)

    # Contrast reduction
    if distortion == "contrast":

        mean = x.mean(axis=(0, 1), keepdims=True)

        factor = 1.0 - 0.99 * strength

        output = mean + factor * (x - mean)

    # Gaussian low-pass
    elif distortion == "low-pass":

        sigma = 20.0 * strength

        output = gaussian_filter(
            x,
            sigma=(sigma, sigma, 0)
        )

    # High-pass filtering
    elif distortion == "high-pass":

        sigma = max(
            0.5,
            12.0 * (1.0 - strength)
        )

        low_frequency = gaussian_filter(
            x,
            sigma=(sigma, sigma, 0)
        )

        high_frequency = x - low_frequency + 0.5

        output = (
            (1.0 - strength) * x
            + strength * high_frequency
        )

    # Uniform noise
    elif distortion == "uniform-noise":

        noise = rng.uniform(
            -0.9,
            0.9,
            size=x.shape[:2]
        )

        output = (
            x
            + strength * noise[:, :, None]
        )

    # Fourier phase scrambling
    elif distortion == "phase-scrambling":

        spectrum = np.fft.fft2(
            x,
            axes=(0, 1)
        )

        random_field = rng.normal(
            size=x.shape[:2]
        )

        random_phase = np.angle(
            np.fft.fft2(random_field)
        )

        random_phase[0, 0] = 0.0

        phase_shift = (
            strength * random_phase
        )

        modified_spectrum = (
            spectrum
            * np.exp(
                1j * phase_shift[:, :, None]
            )
        )

        output = np.fft.ifft2(
            modified_spectrum,
            axes=(0, 1)
        ).real

    # Radial spectral power equalisation
    elif distortion == "power-equalisation":

        height, width = x.shape[:2]

        spectrum = np.fft.fft2(
            x,
            axes=(0, 1)
        )

        radius = np.sqrt(
            np.fft.fftfreq(height)[:, None] ** 2
            + np.fft.fftfreq(width)[None, :] ** 2
        )

        radial_bins = np.floor(
            radius * min(height, width)
        ).astype(int)

        power = np.mean(
            np.abs(spectrum) ** 2,
            axis=2
        )

        counts = np.bincount(
            radial_bins.ravel()
        )

        sums = np.bincount(
            radial_bins.ravel(),
            weights=power.ravel()
        )

        radial_power = (
            sums / np.maximum(counts, 1)
        )

        valid_power = radial_power[1:]
        valid_power = valid_power[
            valid_power > 1e-12
        ]

        target_power = (
            np.median(valid_power)
            if len(valid_power)
            else 1.0
        )

        gain = np.sqrt(
            target_power
            / np.maximum(radial_power, 1e-12)
        )

        gain = np.clip(gain, 0.1, 10.0)

        gain = gain[radial_bins]

        gain[0, 0] = 1.0

        gain = (
            (1.0 - strength)
            + strength * gain
        )

        output = np.fft.ifft2(
            spectrum * gain[:, :, None],
            axes=(0, 1)
        ).real

    else:

        raise ValueError(
            f"Unknown distortion: {distortion}"
        )

    return np.rint(
        np.clip(output, 0, 1) * 255
    ).astype(np.uint8)


# ------------------------------------------------------------
# 5. Load the five frozen AI models
# ------------------------------------------------------------

LIVE_MODEL_CACHE = {}

gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()

for model_name in LIVE_MODELS:

    model, transform = load_ai_model(model_name)

    LIVE_MODEL_CACHE[model_name] = (
        model,
        transform
    )

    print(
        DEMO_MODELS[model_name],
        "| Ready"
    )


# ------------------------------------------------------------
# 6. Live model inference
# ------------------------------------------------------------

@torch.inference_mode()
def live_probabilities(model_name, images):

    model, transform = (
        LIVE_MODEL_CACHE[model_name]
    )

    batch = torch.stack([
        transform(
            Image.fromarray(image)
        )
        for image in images
    ]).to(
        device=AI_DEVICE,
        dtype=torch.float32
    )

    probabilities = torch.softmax(
        model(batch),
        dim=1
    )

    return (
        probabilities.cpu()
        .numpy()
        .astype(np.float64)
    )


# ------------------------------------------------------------
# 7. Original category mapping
# ------------------------------------------------------------

def live_baseline_predict(probabilities):

    scores = (
        probabilities @ AI_MAPPING_MATRIX
    )

    ranking = np.flip(
        np.argsort(scores, axis=1),
        axis=1
    )

    return np.asarray(
        AI_CATEGORY_ORDER
    )[ranking[:, 0]]


# ------------------------------------------------------------
# 8. Adaptive spectral filter selection
# ------------------------------------------------------------

def live_select_filter(model_name, rgb):

    features = aso_extract_features(
        rgb
    ).reshape(1, -1)

    utilities = np.mean(
        [
            selector.predict(features)[0]
            for selector
            in LIVE_SELECTORS[model_name]
        ],
        axis=0
    )

    selected_index = int(
        np.argmax(utilities)
    )

    return ASO_FILTER_NAMES[selected_index]


# ------------------------------------------------------------
# 9. Five-model baseline and hybrid comparison
# ------------------------------------------------------------

def live_evaluate(rgb, actual_category):

    spectrum, bands = aso_fourier(rgb)

    results = []

    optimized_images = {}

    for model_name in LIVE_MODELS:

        filter_name = live_select_filter(
            model_name,
            rgb
        )

        optimized, clipping = aso_apply_filter(
            spectrum,
            bands,
            ASO_FILTERS[filter_name]
        )

        probabilities = live_probabilities(
            model_name,
            [rgb, optimized]
        )

        baseline_prediction = (
            live_baseline_predict(
                probabilities[:1]
            )[0]
        )

        category_sums = (
            probabilities[1:]
            @ CAL_SUM_MATRIX
        )

        hybrid_prediction = (
            calibration_predict(
                category_sums,
                LIVE_PARAMETERS[model_name],
                adaptive=True
            )[0]
        )

        results.append({
            "model": model_name,
            "baseline": str(baseline_prediction),
            "hybrid": str(hybrid_prediction),
            "baseline_correct": bool(
                baseline_prediction == actual_category
            ),
            "hybrid_correct": bool(
                hybrid_prediction == actual_category
            ),
            "filter": filter_name,
            "clipping": float(clipping)
        })

        optimized_images[model_name] = optimized

    return results, optimized_images


# ------------------------------------------------------------
# 10. Engine validation
# ------------------------------------------------------------

sample_reference = live_load_reference(0)

for distortion in LIVE_DISTORTIONS:

    unchanged = live_distort(
        sample_reference,
        distortion,
        severity=0
    )

    np.testing.assert_array_equal(
        unchanged,
        sample_reference
    )

    distorted = live_distort(
        sample_reference,
        distortion,
        severity=60
    )

    assert distorted.shape == sample_reference.shape

    assert distorted.dtype == np.uint8

sample_distorted = live_distort(
    sample_reference,
    "low-pass",
    severity=60
)

sample_results, sample_optimized = live_evaluate(
    sample_distorted,
    live_images.iloc[0]["category"]
)

assert len(sample_results) == 5
assert len(sample_optimized) == 5

print("\n" + "=" * 60)
print("VISUALLIMIT LIVE ENGINE READY")
print("=" * 60)

print("Reference images:", LIVE_IMAGE_COUNT)
print("Distortion types:", len(LIVE_DISTORTIONS))
print("Loaded AI models:", len(LIVE_MODEL_CACHE))
print("Restored selectors:", sum(
    len(x) for x in LIVE_SELECTORS.values()
))
print("Category parameter sets:", len(LIVE_PARAMETERS))
print("Distortion validation: PASSED")
print("Live inference validation: PASSED")
print("New model training: 0")
print("Previous research results modified: 0")

display(pd.DataFrame(sample_results))

# %% Original notebook cell 346
# ============================================================
# VISUALLIMIT — UNIFIED INTERACTIVE LABORATORY
# ============================================================

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import random

from PIL import Image
from io import BytesIO

# ------------------------------------------------------------
# 1. Session management
# ------------------------------------------------------------

def live_initial_state():

    return {
        "index": random.randrange(LIVE_IMAGE_COUNT),
        "history": {},
        "results": [],
        "optimized_images": {},
        "revealed": False,
        "distorted": None,
        "distortion": "low-pass",
        "severity": 60
    }


LIVE_RESULT_COLUMNS = [
    "Model",
    "Temel tahmin",
    "Temel sonuç",
    "Hibrit tahmin",
    "Hibrit sonuç",
    "Seçilen filtre"
]


def live_empty_table():

    return pd.DataFrame(
        columns=LIVE_RESULT_COLUMNS
    )


def live_experiment_key(state):

    return int(state["index"])


def live_score_text(state):

    history = state["history"]

    total = len(history)

    correct = sum(
        int(item["correct"])
        for item in history.values()
    )

    if total == 0:
        return "Henüz tamamlanmış deney bulunmuyor."

    accuracy = 100 * correct / total

    return (
        f"**%{accuracy:.1f}** kişisel doğruluk"
        f" · {correct}/{total} doğru tahmin"
    )


# ------------------------------------------------------------
# 2. Prepare a new stimulus
# ------------------------------------------------------------

def live_refresh(state, distortion, severity):

    state = dict(
        state or live_initial_state()
    )

    state["distortion"] = distortion
    state["severity"] = int(severity)

    reference = live_load_reference(
        state["index"]
    )

    seed = 42 + int(state["index"])

    distorted = live_distort(
        reference,
        distortion,
        severity,
        seed=seed
    )

    state["distorted"] = distorted
    state["revealed"] = False
    state["results"] = []
    state["optimized_images"] = {}

    metadata = (
        f"**Görüntü {state['index'] + 1}"
        f" / {LIVE_IMAGE_COUNT}**"
        f" · {LIVE_DISTORTIONS[distortion]}"
        f" · Şiddet: {int(severity)}/100"
    )

    key = live_experiment_key(state)

    already_answered = key in state["history"]

    message = (
        "Bu kaynak görüntüyü daha önce tamamladınız. "
        "Yeni bozulmaları inceleyebilirsiniz ancak "
        "kişisel puanınız değişmez."
        if already_answered
        else "Nesneyi tahmin ederek sonucu açın."
    )

    return (
        state,
        distorted,
        None,
        metadata,
        gr.update(
            value=None,
            interactive=True
        ),
        gr.update(interactive=True),
        message,
        live_empty_table(),
        None,
        "Optimizasyon sonuçları henüz hazır değil.",
        live_score_text(state)
    )


# ------------------------------------------------------------
# 3. Image navigation
# ------------------------------------------------------------

def live_navigate(
    state,
    distortion,
    severity,
    action
):

    state = dict(
        state or live_initial_state()
    )

    current = state["index"]

    if action == "next":

        state["index"] = (
            current + 1
        ) % LIVE_IMAGE_COUNT

    elif action == "previous":

        state["index"] = (
            current - 1
        ) % LIVE_IMAGE_COUNT

    elif action == "random":

        candidates = [
            i for i in range(LIVE_IMAGE_COUNT)
            if i != current
            and i not in state["history"]
        ]

        if not candidates:

            candidates = [
                i for i in range(LIVE_IMAGE_COUNT)
                if i != current
            ]

        state["index"] = random.choice(
            candidates or [current]
        )

    return live_refresh(
        state,
        distortion,
        severity
    )


# ------------------------------------------------------------
# 4. Optimization visualization
# ------------------------------------------------------------

def live_show_optimization(model_name, state):

    if not state or not state["revealed"]:

        return (
            None,
            "Önce tahmininizi onaylayın."
        )

    record = next(
        item for item in state["results"]
        if item["model"] == model_name
    )

    filter_name = record["filter"]

    weights = ASO_FILTERS[filter_name]

    text = f"""
### {DEMO_MODELS[model_name]}

**Seçilen filtre:** {DEMO_FILTER_NAMES[filter_name]}

#### Frekans bantlarına uygulanan kazançlar

| Frekans bandı | Kazanç |
|---|---:|
| Çok düşük | {weights[0]:.2f} |
| Düşük | {weights[1]:.2f} |
| Orta | {weights[2]:.2f} |
| Yüksek | {weights[3]:.2f} |

**Piksel kırpılma oranı:** %{100 * record['clipping']:.2f}

**Temel tahmin:** {DEMO_CATEGORIES[record['baseline']]}

**Hibrit tahmin:** {DEMO_CATEGORIES[record['hybrid']]}
"""

    return (
        state["optimized_images"][model_name],
        text
    )


# ------------------------------------------------------------
# 5. Submit prediction and reveal results
# ------------------------------------------------------------

def live_submit(answer, state, selected_model):

    if not answer:

        raise gr.Error(
            "Lütfen bir nesne kategorisi seçin."
        )

    if state is None or state["distorted"] is None:

        raise gr.Error(
            "Önce bir görüntü seçin."
        )

    state = dict(state)

    actual = str(
        live_images.iloc[
            state["index"]
        ]["category"]
    )

    key = live_experiment_key(state)

    history = dict(state["history"])

    already_answered = key in history

    # Live inference
    results, optimized_images = live_evaluate(
        state["distorted"],
        actual
    )

    # Record only the first attempt per catalogue image
    if not already_answered:

        history[key] = {
            "answer": answer,
            "correct": bool(answer == actual)
        }

    state["history"] = history

    correct = answer == actual

    state["results"] = results
    state["optimized_images"] = optimized_images
    state["revealed"] = True

    baseline_correct = sum(
        int(item["baseline_correct"])
        for item in results
    )

    hybrid_correct = sum(
        int(item["hybrid_correct"])
        for item in results
    )

    status = (
        "Doğru tahmin"
        if correct
        else "Yanlış tahmin"
    )

    status_color = (
        "#166534"
        if correct
        else "#b42318"
    )

    repeat_note = (
        "<p class='vl-muted'>"
        "Bu görüntü daha önce puanlandığı için "
        "kişisel istatistikleriniz değişmedi."
        "</p>"
        if already_answered
        else ""
    )

    feedback = f"""
    <div class="vl-feedback">

        <div class="vl-feedback-status"
             style="color:{status_color}">
            {status}
        </div>

        <div class="vl-feedback-grid">

            <div>
                <div class="vl-small-label">
                    SİZİN TAHMİNİNİZ
                </div>
                <div class="vl-feedback-value">
                    {DEMO_CATEGORIES[answer]}
                </div>
            </div>

            <div>
                <div class="vl-small-label">
                    DOĞRU CEVAP
                </div>
                <div class="vl-feedback-value">
                    {DEMO_CATEGORIES[actual]}
                </div>
            </div>

            <div>
                <div class="vl-small-label">
                    TEMEL MODELLER
                </div>
                <div class="vl-feedback-value">
                    {baseline_correct}/5
                </div>
            </div>

            <div>
                <div class="vl-small-label">
                    HİBRİT MODELLER
                </div>
                <div class="vl-feedback-value">
                    {hybrid_correct}/5
                </div>
            </div>

        </div>

        {repeat_note}

    </div>
    """

    records = []

    for item in results:

        records.append({
            "Model": DEMO_MODELS[item["model"]],

            "Temel tahmin":
                DEMO_CATEGORIES[item["baseline"]],

            "Temel sonuç": (
                "Doğru"
                if item["baseline_correct"]
                else "Yanlış"
            ),

            "Hibrit tahmin":
                DEMO_CATEGORIES[item["hybrid"]],

            "Hibrit sonuç": (
                "Doğru"
                if item["hybrid_correct"]
                else "Yanlış"
            ),

            "Seçilen filtre":
                DEMO_FILTER_NAMES[item["filter"]]
        })

    table = pd.DataFrame(
        records,
        columns=LIVE_RESULT_COLUMNS
    )

    optimized_image, optimization_text = (
        live_show_optimization(
            selected_model,
            state
        )
    )

    return (
        state,
        live_load_reference(state["index"]),
        gr.update(
            value=answer,
            interactive=False
        ),
        gr.update(interactive=False),
        feedback,
        table,
        optimized_image,
        optimization_text,
        live_score_text(state)
    )


# ------------------------------------------------------------
# 6. Reset personal experiment
# ------------------------------------------------------------

def live_reset(distortion, severity):

    return live_refresh(
        live_initial_state(),
        distortion,
        severity
    )


# ------------------------------------------------------------
# 7. Safe Matplotlib to RGB PNG conversion
# ------------------------------------------------------------

def live_figure_to_image(fig):

    buffer = BytesIO()

    try:

        fig.savefig(
            buffer,
            format="png",
            dpi=150,
            bbox_inches="tight",
            facecolor="white",
            transparent=False
        )

        buffer.seek(0)

        with Image.open(buffer) as image:

            result = image.convert("RGB").copy()

    finally:

        buffer.close()
        plt.close(fig)

    return result


# ------------------------------------------------------------
# 8. Academic research accuracy figure
# ------------------------------------------------------------

def live_research_accuracy_plot():

    frame = pd.read_csv(
        FINAL_DIR / "final_summary.csv"
    )

    baseline = (
        frame.loc[
            frame["method"].eq("Baseline")
        ]
        .set_index("model")
        .loc[LIVE_MODELS, "accuracy"]
        .to_numpy() * 100
    )

    hybrid = (
        frame.loc[
            frame["method"].eq("Hybrid")
        ]
        .set_index("model")
        .loc[LIVE_MODELS, "accuracy"]
        .to_numpy() * 100
    )

    positions = np.arange(len(LIVE_MODELS))

    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "text.color": "#172521",
        "axes.labelcolor": "#172521",
        "xtick.color": "#34433e",
        "ytick.color": "#34433e"
    }):

        fig, ax = plt.subplots(
            figsize=(11, 4.5),
            facecolor="white"
        )

        baseline_bars = ax.bar(
            positions - 0.18,
            baseline,
            width=0.34,
            color="#cbd5d1",
            label="Temel model"
        )

        hybrid_bars = ax.bar(
            positions + 0.18,
            hybrid,
            width=0.34,
            color="#245c4c",
            label="Hibrit optimizasyon"
        )

        ax.bar_label(
            baseline_bars,
            fmt="%.1f",
            padding=4,
            fontsize=9,
            color="#64716b"
        )

        ax.bar_label(
            hybrid_bars,
            fmt="%.1f",
            padding=4,
            fontsize=9,
            color="#245c4c"
        )

        ax.axhline(
            100 * 2581 / 4384,
            color="#64748b",
            linestyle="--",
            linewidth=1.5,
            label="İnsan doğruluğu"
        )

        ax.set_xticks(
            positions,
            [
                DEMO_MODELS[model]
                for model in LIVE_MODELS
            ]
        )

        ax.set_ylabel("Doğruluk (%)")

        ax.set_ylim(0, 85)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.spines["left"].set_color("#dfe5e2")
        ax.spines["bottom"].set_color("#dfe5e2")

        ax.grid(
            axis="y",
            alpha=0.15
        )

        ax.set_axisbelow(True)

        ax.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.15),
            ncol=3
        )

        fig.tight_layout()

        return live_figure_to_image(fig)


# ------------------------------------------------------------
# 9. Academic research table
# ------------------------------------------------------------

def live_research_table():

    frame = pd.read_csv(
        FINAL_DIR / "final_summary.csv"
    )

    table = frame.pivot(
        index="model",
        columns="method",
        values="accuracy"
    )

    table = table.loc[
        LIVE_MODELS,
        list(DEMO_METHODS)
    ]

    table = (table * 100).round(2)

    table = table.rename(
        index=DEMO_MODELS,
        columns=DEMO_METHODS
    )

    table.columns.name = None

    return table.reset_index().rename(
        columns={"model": "Model"}
    )


# Prepare static research outputs once

LIVE_RESEARCH_IMAGE = live_research_accuracy_plot()

LIVE_RESEARCH_TABLE = live_research_table()

assert LIVE_RESEARCH_IMAGE.mode == "RGB"

assert len(LIVE_RESEARCH_TABLE) == 5

print("Research figure: RGB PNG ready")


# ------------------------------------------------------------
# 10. Consistent light theme
# ------------------------------------------------------------

LIVE_THEME = gr.themes.Base(
    primary_hue="teal",
    neutral_hue="gray",
    font=["Inter", "Arial", "sans-serif"]
).set(

    body_background_fill="#ffffff",
    body_background_fill_dark="#ffffff",

    body_text_color="#172521",
    body_text_color_dark="#172521",

    block_background_fill="#ffffff",
    block_background_fill_dark="#ffffff",

    block_label_text_color="#34433e",
    block_label_text_color_dark="#34433e",

    block_title_text_color="#172521",
    block_title_text_color_dark="#172521",

    input_background_fill="#f6f8f7",
    input_background_fill_dark="#f6f8f7",

    block_border_width="0px",
    block_shadow="none",
    block_shadow_dark="none",

    button_primary_background_fill="#245c4c",
    button_primary_background_fill_dark="#245c4c",

    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",

    button_secondary_background_fill="#f3f5f4",
    button_secondary_background_fill_dark="#f3f5f4",

    button_secondary_text_color="#172521",
    button_secondary_text_color_dark="#172521"
)


# ------------------------------------------------------------
# 11. Professional page styling
# ------------------------------------------------------------

LIVE_CSS = """

html,
body,
gradio-app,
main,
.app {
    background: #ffffff !important;
    color: #172521 !important;
    color-scheme: light !important;
}

html, body {
    margin: 0 !important;
    padding: 0 !important;
    min-height: 100vh !important;
}

.gradio-container,
.gradio-container.dark,
.dark .gradio-container {

    background: #ffffff !important;
    color: #172521 !important;

    max-width: 1240px !important;
    width: 100% !important;

    margin: 0 auto !important;
    padding: 28px 40px 48px !important;

    box-sizing: border-box !important;

    font-family:
        Inter, Arial, sans-serif !important;

    --body-background-fill: #ffffff !important;
    --body-text-color: #172521 !important;
    --body-text-color-subdued: #64716b !important;
    --block-background-fill: #ffffff !important;
    --block-label-text-color: #34433e !important;
    --input-background-fill: #f6f8f7 !important;
    --border-color-primary: #dfe5e2 !important;
}

#vl-brand {

    padding-bottom: 16px !important;

    border-bottom: 1px solid #e3e8e5;

    margin-bottom: 14px !important;
}

.vl-brand-row {

    display: flex;

    justify-content: space-between;

    align-items: center;

    gap: 16px;
}

.vl-logo {

    font-size: 27px;

    font-weight: 800;

    letter-spacing: -1.1px;

    color: #172521;
}

.vl-brand-label {

    font-size: 12px;

    color: #64716b;

    letter-spacing: 1px;
}

#vl-intro {

    padding: 12px 0 18px !important;
}

.vl-eyebrow {

    font-size: 11px;

    letter-spacing: 1.8px;

    font-weight: 600;

    color: #245c4c;
}

.vl-heading {

    font-size: clamp(28px, 3.4vw, 43px);

    font-weight: 750;

    letter-spacing: -1.6px;

    line-height: 1.2;

    margin: 10px 0 !important;

    color: #172521;
}

.vl-description {

    font-size: 15px;

    line-height: 1.6;

    color: #64716b;

    max-width: 780px;
}

.vl-section {

    border-top: 1px solid #e3e8e5;

    padding-top: 22px;

    margin-top: 20px;
}

.vl-section-number {

    color: #245c4c;

    font-size: 11px;

    font-weight: 700;

    letter-spacing: 1.4px;
}

.vl-section h2 {

    font-size: 23px;

    font-weight: 700;

    color: #172521 !important;

    margin: 6px 0 !important;

    letter-spacing: -0.5px;
}

.vl-section p {

    color: #64716b !important;

    font-size: 14px;

    margin-bottom: 8px;
}

.vl-image {

    background: #f4f6f5 !important;

    border: 1px solid #e3e8e5 !important;

    border-radius: 8px !important;

    box-shadow: none !important;

    overflow: hidden !important;
}

.vl-image img {

    object-fit: contain !important;
}

.vl-image label {

    color: #34433e !important;
}

#vl-answers {

    background: #ffffff !important;

    border: none !important;
}

#vl-answers .wrap {

    display: grid !important;

    grid-template-columns:
        repeat(8, minmax(0, 1fr)) !important;

    gap: 8px !important;
}

#vl-answers label {

    background: #ffffff !important;

    border: 1px solid #dfe5e2 !important;

    border-radius: 6px !important;

    padding: 10px 8px !important;

    color: #172521 !important;

    font-size: 13px !important;

    min-width: 0 !important;
}

#vl-answers label.selected,
#vl-answers label:has(input:checked) {

    background: #eaf3ee !important;

    border-color: #245c4c !important;
}

input, textarea, select {

    color: #172521 !important;

    background-color: #f6f8f7 !important;
}

button {

    box-shadow: none !important;

    background-image: none !important;

    border-radius: 6px !important;

    font-weight: 600 !important;
}

button.primary {

    background: #245c4c !important;

    color: #ffffff !important;

    border: none !important;
}

button.secondary {

    background: #f3f5f4 !important;

    color: #172521 !important;

    border: 1px solid #dfe5e2 !important;
}

.vl-feedback {

    padding: 18px 0;

    font-size: 15px;

    line-height: 1.6;

    color: #172521;
}

.vl-feedback-status {

    font-size: 19px;

    font-weight: 700;

    margin-bottom: 15px;
}

.vl-feedback-grid {

    display: grid;

    grid-template-columns:
        repeat(4, minmax(0, 1fr));

    gap: 20px;
}

.vl-small-label {

    font-size: 10px;

    font-weight: 600;

    color: #64716b;

    letter-spacing: 0.8px;
}

.vl-feedback-value {

    font-size: 22px;

    font-weight: 700;

    color: #172521;

    margin-top: 4px;
}

.vl-muted {

    font-size: 12px;

    color: #64716b;

    margin-top: 12px;
}

.vl-metrics {

    display: grid;

    grid-template-columns:
        repeat(4, minmax(0, 1fr));

    gap: 24px;

    padding: 12px 0 24px;
}

.vl-metric-value {

    font-size: 29px;

    font-weight: 750;

    color: #245c4c;

    letter-spacing: -0.7px;
}

.vl-metric-label {

    color: #64716b;

    font-size: 12px;

    margin-top: 4px;
}

.prose,
.prose p,
.prose h1,
.prose h2,
.prose h3,
.prose li,
.prose strong {

    color: #172521 !important;
}

#vl-research-plot {

    border: none !important;

    background: #ffffff !important;

    box-shadow: none !important;
}

#vl-research-plot img {

    object-fit: contain !important;
}

footer {

    display: none !important;
}

@media (max-width: 850px) {

    .gradio-container {

        padding: 20px !important;
    }

    #vl-answers .wrap {

        grid-template-columns:
            repeat(4, minmax(0, 1fr)) !important;
    }

    .vl-metrics,
    .vl-feedback-grid {

        grid-template-columns:
            repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 480px) {

    .gradio-container {

        padding: 16px !important;
    }

    .vl-brand-label {

        display: none;
    }

    #vl-answers .wrap {

        grid-template-columns:
            repeat(2, minmax(0, 1fr)) !important;
    }
}

"""


# ------------------------------------------------------------
# 12. Force consistent light appearance
# ------------------------------------------------------------

LIVE_JS = """
() => {

    document.documentElement.classList.remove('dark');

    document.body.classList.remove('dark');

    document.documentElement.style.background =
        '#ffffff';

    document.body.style.background =
        '#ffffff';

    document.documentElement.style.colorScheme =
        'light';

    const url = new URL(window.location.href);

    if (url.searchParams.get('__theme') !== 'light') {

        url.searchParams.set('__theme', 'light');

        window.location.replace(url.toString());
    }
}
"""


# ------------------------------------------------------------
# 13. Build the unified application
# ------------------------------------------------------------

with gr.Blocks(
    theme=LIVE_THEME,
    css=LIVE_CSS,
    js=LIVE_JS,
    title="VisualLimit — Görsel Algı Laboratuvarı"
) as visual_limit_demo:

    session = gr.State(
        value=live_initial_state
    )

    # ========================================================
    # HEADER
    # ========================================================

    gr.HTML(
        """
        <div class="vl-brand-row">

            <div class="vl-logo">
                VisualLimit.
            </div>

            <div class="vl-brand-label">
                GÖRSEL ALGI LABORATUVARI
            </div>

        </div>
        """,
        elem_id="vl-brand"
    )

    gr.HTML(
        """
        <div class="vl-eyebrow">
            BİLGİSAYARLI GÖRME / İNTERAKTİF ARAŞTIRMA
        </div>

        <div class="vl-heading">
            Görmek, tanımak için yeterli mi?
        </div>

        <div class="vl-description">

            Görsel bilgi azaldığında insan ve yapay zekâ
            algısının nasıl değiştiğini keşfedin.
            Nesneyi tahmin edin ve spektral optimizasyonun
            model kararlarına etkisini inceleyin.

        </div>
        """,
        elem_id="vl-intro"
    )

    # ========================================================
    # SECTION 01 — EXPERIMENT
    # ========================================================

    gr.HTML(
        """
        <div class="vl-section">

            <div class="vl-section-number">
                01 / DENEY
            </div>

            <h2>Algı laboratuvarı</h2>

            <p>
                Bozulma türünü ve şiddetini belirleyin.
                Referans görüntü tahmininizden sonra açılır.
            </p>

        </div>
        """
    )

    with gr.Row():

        distortion_input = gr.Dropdown(
            choices=LIVE_DISTORTION_OPTIONS,
            value="low-pass",
            label="Bozulma türü",
            interactive=True,
            scale=1
        )

        severity_input = gr.Slider(
            minimum=0,
            maximum=100,
            step=5,
            value=60,
            label="Bozulma şiddeti",
            interactive=True,
            scale=2
        )

    with gr.Row():

        previous_button = gr.Button(
            "← Önceki görüntü"
        )

        random_button = gr.Button(
            "Rastgele görüntü"
        )

        next_button = gr.Button(
            "Sonraki görüntü →"
        )

    image_metadata = gr.Markdown()

    # Side-by-side stimulus and reference images

    with gr.Row(equal_height=True):

        stimulus_image = gr.Image(
            label="Deney görüntüsü",
            height=310,
            format="png",
            interactive=False,
            show_download_button=False,
            show_fullscreen_button=False,
            elem_classes=["vl-image"]
        )

        reference_image = gr.Image(
            label=(
                "Referans görüntü · "
                "Tahminden sonra açılır"
            ),
            height=310,
            format="png",
            interactive=False,
            show_download_button=False,
            show_fullscreen_button=False,
            elem_classes=["vl-image"]
        )

    answer_input = gr.Radio(
        choices=LIVE_CATEGORY_OPTIONS,
        label="Görüntüde hangi nesne bulunuyor?",
        interactive=True,
        elem_id="vl-answers"
    )

    submit_button = gr.Button(
        "Tahmini onayla ve modelleri çalıştır",
        variant="primary"
    )

    feedback = gr.HTML(
        "Nesneyi tahmin ederek sonucu açın."
    )

    with gr.Row():

        score_text = gr.Markdown(
            "Henüz tamamlanmış deney bulunmuyor."
        )

        reset_button = gr.Button(
            "Kişisel deneyi sıfırla",
            scale=0
        )

    # ========================================================
    # SECTION 02 — MODEL COMPARISON
    # ========================================================

    gr.HTML(
        """
        <div class="vl-section">

            <div class="vl-section-number">
                02 / KARŞILAŞTIRMA
            </div>

            <h2>Yapay zekâ nasıl algılıyor?</h2>

            <p>
                Beş modelin temel ve hibrit tahminleri
                canlı olarak hesaplanır.
            </p>

        </div>
        """
    )

    result_table = gr.Dataframe(
        value=live_empty_table(),
        headers=LIVE_RESULT_COLUMNS,
        interactive=False,
        wrap=True
    )

    # ========================================================
    # SECTION 03 — OPTIMIZATION
    # ========================================================

    gr.HTML(
        """
        <div class="vl-section">

            <div class="vl-section-number">
                03 / OPTİMİZASYON
            </div>

            <h2>Spektral müdahaleyi inceleyin</h2>

            <p>
                Seçilen modelin uyguladığı frekans
                filtresini ve işlenmiş görüntüyü
                karşılaştırın.
            </p>

        </div>
        """
    )

    model_input = gr.Dropdown(
        choices=[
            (label, key)
            for key, label in DEMO_MODELS.items()
        ],
        value="convnext_tiny",
        label="İncelenecek model"
    )

    with gr.Row(equal_height=True):

        optimized_image = gr.Image(
            label="Spektral olarak işlenmiş görüntü",
            height=300,
            format="png",
            interactive=False,
            show_download_button=False,
            elem_classes=["vl-image"]
        )

        optimization_text = gr.Markdown(
            "Optimizasyon sonuçları henüz hazır değil."
        )

    # ========================================================
    # SECTION 04 — ACADEMIC RESEARCH
    # ========================================================

    gr.HTML(
        """
        <div class="vl-section">

            <div class="vl-section-number">
                04 / ARAŞTIRMA
            </div>

            <h2>Akademik araştırma bulguları</h2>

            <p>
                Aşağıdaki sonuçlar canlı demodan bağımsız,
                daha önce gerçekleştirilen test
                deneylerine aittir.
            </p>

        </div>

        <div class="vl-metrics">

            <div>

                <div class="vl-metric-value">
                    1.096
                </div>

                <div class="vl-metric-label">
                    Test görüntüsü
                </div>

            </div>

            <div>

                <div class="vl-metric-value">
                    %58,87
                </div>

                <div class="vl-metric-label">
                    İnsan doğruluğu
                </div>

            </div>

            <div>

                <div class="vl-metric-value">
                    +2,01 yp
                </div>

                <div class="vl-metric-label">
                    Ortalama hibrit doğruluk artışı
                </div>

            </div>

            <div>

                <div class="vl-metric-value">
                    −%48,49
                </div>

                <div class="vl-metric-label">
                    Yanlış saat tahminlerindeki azalma
                </div>

            </div>

        </div>
        """
    )

    # RGB PNG instead of gr.Plot
    # Prevents unsupported WebP image mode error

    gr.Image(
        value=LIVE_RESEARCH_IMAGE,
        label="İnsan ve yapay zekâ performansı",
        format="png",
        interactive=False,
        show_download_button=False,
        show_fullscreen_button=True,
        height=420,
        elem_id="vl-research-plot"
    )

    gr.Markdown(
        "### Beş optimizasyon yönteminin karşılaştırılması"
    )

    gr.Dataframe(
        value=LIVE_RESEARCH_TABLE,
        interactive=False,
        wrap=True
    )

    gr.Markdown(
        """
        *Tablodaki bütün performans değerleri
        yüzde doğruluk olarak gösterilmektedir.*
        """
    )

    # ========================================================
    # EXPERIMENT NOTES
    # ========================================================

    with gr.Accordion(
        "Deney protokolü ve bilimsel açıklamalar",
        open=False
    ):

        gr.Markdown(
            """
### Deney hakkında

Canlı laboratuvar, referans koşulundaki görüntülerden
yeni görsel uyaranlar üretir. Bozulma şiddeti 0–100
arasında ayarlanabilen demo ölçeğidir; özgün akademik
deney seviyeleriyle birebir aynı değildir.

Yeni uyaranlar için kayıtlı insan deney sonuçları
bulunmamaktadır. Kişisel başarı oranı yalnızca
bu oturumdaki ilk görüntü tahminlerini temsil eder.

Referans görüntü ile spektral olarak işlenmiş görüntü
farklı kavramlardır. Spektral optimizasyonun amacı
model kararlarını iyileştirmektir; kaybolan görsel
bilginin tamamen geri getirilmesini garanti etmez.

Hibrit yöntem, adaptif spektral filtre seçimi ile
kategori optimizasyonunu birleştirir. Her görüntüde
iyileşme sağlayacağı garanti edilmez.

Akademik araştırma bölümünde daha önce tamamlanan
1.096 görüntülük test deneyinin sonuçları gösterilir.
Canlı demo bu sonuçları değiştirmez.
"""
        )

    # ========================================================
    # 14. EVENT CONNECTIONS
    # ========================================================

    refresh_outputs = [
        session,
        stimulus_image,
        reference_image,
        image_metadata,
        answer_input,
        submit_button,
        feedback,
        result_table,
        optimized_image,
        optimization_text,
        score_text
    ]

    refresh_inputs = [
        session,
        distortion_input,
        severity_input
    ]

    # Initial page load

    visual_limit_demo.load(
        fn=live_refresh,
        inputs=refresh_inputs,
        outputs=refresh_outputs,
        concurrency_id="visuallimit",
        concurrency_limit=1
    )

    # Distortion selection

    distortion_input.input(
        fn=live_refresh,
        inputs=refresh_inputs,
        outputs=refresh_outputs,
        concurrency_id="visuallimit",
        concurrency_limit=1
    )

    # Severity adjustment

    severity_input.release(
        fn=live_refresh,
        inputs=refresh_inputs,
        outputs=refresh_outputs,
        concurrency_id="visuallimit",
        concurrency_limit=1
    )

    # Previous image

    previous_button.click(
        fn=lambda s, d, v: live_navigate(
            s, d, v, "previous"
        ),
        inputs=refresh_inputs,
        outputs=refresh_outputs,
        concurrency_id="visuallimit",
        concurrency_limit=1
    )

    # Next image

    next_button.click(
        fn=lambda s, d, v: live_navigate(
            s, d, v, "next"
        ),
        inputs=refresh_inputs,
        outputs=refresh_outputs,
        concurrency_id="visuallimit",
        concurrency_limit=1
    )

    # Random image

    random_button.click(
        fn=lambda s, d, v: live_navigate(
            s, d, v, "random"
        ),
        inputs=refresh_inputs,
        outputs=refresh_outputs,
        concurrency_id="visuallimit",
        concurrency_limit=1
    )

    # User prediction and live AI inference

    submit_button.click(
        fn=live_submit,
        inputs=[
            answer_input,
            session,
            model_input
        ],
        outputs=[
            session,
            reference_image,
            answer_input,
            submit_button,
            feedback,
            result_table,
            optimized_image,
            optimization_text,
            score_text
        ],
        show_progress="full",
        concurrency_id="visuallimit",
        concurrency_limit=1
    )

    # Inspect selected model optimization

    model_input.input(
        fn=live_show_optimization,
        inputs=[
            model_input,
            session
        ],
        outputs=[
            optimized_image,
            optimization_text
        ],
        concurrency_id="visuallimit",
        concurrency_limit=1
    )

    # Reset experiment

    reset_button.click(
        fn=live_reset,
        inputs=[
            distortion_input,
            severity_input
        ],
        outputs=refresh_outputs,
        concurrency_id="visuallimit",
        concurrency_limit=1
    )


# ------------------------------------------------------------
# 15. Launch application
# ------------------------------------------------------------

print("=" * 60)
print("VISUALLIMIT UNIFIED INTERFACE READY")
print("=" * 60)

print("Reference images:", LIVE_IMAGE_COUNT)
print("AI models:", len(LIVE_MODELS))
print("Distortion types:", len(LIVE_DISTORTIONS))
print("Research figure mode:", LIVE_RESEARCH_IMAGE.mode)
print("Image output format: PNG")
print("Theme: Light")
print("New model training: 0")
print("Previous research results modified: 0")

visual_limit_demo.queue(
    default_concurrency_limit=1
).launch(
    share=True,
    debug=True,
    show_error=True,
    inline=False
)
