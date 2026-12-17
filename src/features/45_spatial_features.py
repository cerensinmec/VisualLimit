# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 185

# ============================================================
# 45 — SPATIAL AND STRUCTURAL FEATURE ANALYSIS
# VisualLimit
# ============================================================

import json
import time
import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.ndimage import gaussian_filter, uniform_filter
from skimage.feature import (
    graycomatrix,
    graycoprops,
    local_binary_pattern
)
from IPython.display import display

assert pixel_visualization_readiness["pixel_visualization_ready"]
assert len(ip_benchmark_df) == 7360

SPATIAL_STAGE = "spatial_features_v1"

SPATIAL_DATA_PATH = (
    IP_TABLES_DIR / "024_spatial_features.csv"
)

SPATIAL_BENCHMARK_PATH = (
    IP_TABLES_DIR / "026_spatial_human_benchmark.csv"
)

# ============================================================
# 1. ANALYSIS CONFIGURATION
# ============================================================

SPATIAL_PARAMETERS = {
    "glcm_levels": 32,
    "glcm_distances": [1, 2, 4],
    "glcm_angles": [0, 45, 90, 135],
    "lbp_points": 8,
    "lbp_radius": 1,
    "canny_low": 50,
    "canny_high": 150,
    "local_window": 7,
    "tensor_sigma": 1.0
}

EPS = 1e-12

print("=" * 65)
print("SPATIAL AND STRUCTURAL FEATURE ANALYSIS")
print("=" * 65)

for key, value in SPATIAL_PARAMETERS.items():
    print(f"{key:<25}: {value}")


# ============================================================
# 2. STATISTICAL HELPER FUNCTIONS
# ============================================================

def spatial_summary(values, prefix):

    values = np.asarray(
        values,
        dtype=np.float64
    ).ravel()

    return {
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_std": float(values.std()),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_p95": float(np.percentile(values, 95)),
        f"{prefix}_max": float(values.max())
    }


def probability_entropy(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    probabilities = probabilities[
        probabilities > 0
    ]

    return float(
        -np.sum(
            probabilities * np.log2(probabilities)
        )
    )


def spatial_correlation(a, b):

    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()

    a = a - a.mean()
    b = b - b.mean()

    denominator = np.sqrt(
        np.dot(a, a) * np.dot(b, b)
    )

    if denominator <= EPS:
        return None

    return float(
        np.clip(
            np.dot(a, b) / denominator,
            -1, 1
        )
    )


# ============================================================

# %% Original notebook cell 186
# 3. SPATIAL FEATURE EXTRACTOR
# ============================================================

def extract_spatial_features(
    native,
    mode,
    rgb,
    gray,
    glcm_levels,
    glcm_distances,
    glcm_angles,
    lbp_points,
    lbp_radius,
    canny_low,
    canny_high,
    local_window,
    tensor_sigma
):

    gray = np.ascontiguousarray(
        gray,
        dtype=np.float32
    )

    gray_u8 = np.rint(
        np.clip(gray, 0, 1) * 255
    ).astype(np.uint8)

    features = {}

    # --------------------------------------------------------
    # A. SHANNON ENTROPY
    # --------------------------------------------------------

    histogram = np.bincount(
        gray_u8.ravel(),
        minlength=256
    ).astype(np.float64)

    probabilities = histogram / histogram.sum()

    entropy = probability_entropy(probabilities)

    features.update({
        "shannon_entropy": entropy,
        "normalized_entropy": entropy / 8.0,
        "intensity_uniformity": float(
            np.sum(probabilities ** 2)
        ),
        "occupied_intensity_levels": int(
            np.count_nonzero(histogram)
        )
    })

    # --------------------------------------------------------
    # B. SOBEL GRADIENTS
    # --------------------------------------------------------

    gx = cv2.Sobel(
        gray,
        cv2.CV_32F,
        1, 0,
        ksize=3,
        scale=1 / 8
    )

    gy = cv2.Sobel(
        gray,
        cv2.CV_32F,
        0, 1,
        ksize=3,
        scale=1 / 8
    )

    gradient = np.hypot(gx, gy)

    features.update(
        spatial_summary(
            gradient,
            "gradient_magnitude"
        )
    )

    features.update({
        "horizontal_gradient_energy": float(
            np.mean(gx ** 2)
        ),
        "vertical_gradient_energy": float(
            np.mean(gy ** 2)
        ),
        "gradient_energy": float(
            np.mean(gradient ** 2)
        ),
        "gradient_nonzero_ratio": float(
            np.mean(gradient > 1e-6)
        ),
        "strong_gradient_ratio": float(
            np.mean(gradient > 0.1)
        )
    })

    # --------------------------------------------------------
    # C. GRADIENT ORIENTATION
    # --------------------------------------------------------

    orientation = np.mod(
        np.arctan2(gy, gx),
        np.pi
    )

    orientation_hist, _ = np.histogram(
        orientation.ravel(),
        bins=18,
        range=(0, np.pi),
        weights=gradient.ravel().astype(np.float64)
    )

    orientation_total = orientation_hist.sum()

    if orientation_total > EPS:

        orientation_probs = (
            orientation_hist / orientation_total
        )

        orientation_entropy = probability_entropy(
            orientation_probs
        )

        features.update({
            "gradient_orientation_entropy":
                orientation_entropy,
            "gradient_orientation_entropy_normalized":
                orientation_entropy / np.log2(18),
            "dominant_orientation_strength": float(
                orientation_probs.max()
            )
        })

    else:

        features.update({
            "gradient_orientation_entropy": None,
            "gradient_orientation_entropy_normalized": None,
            "dominant_orientation_strength": None
        })

    # --------------------------------------------------------
    # D. CANNY EDGE DETECTION
    # --------------------------------------------------------

    edges = cv2.Canny(
        gray_u8,
        canny_low,
        canny_high,
        L2gradient=True
    )

    edge_mask = edges > 0

    features.update({
        "canny_edge_count": int(
            edge_mask.sum()
        ),
        "canny_edge_density": float(
            edge_mask.mean()
        )
    })

    # Edge connected components

    component_count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            edge_mask.astype(np.uint8),
            connectivity=8
        )
    )

    component_sizes = stats[
        1:, cv2.CC_STAT_AREA
    ]

    features.update({
        "edge_component_count": int(
            component_count - 1
        ),
        "mean_edge_component_size": float(
            component_sizes.mean()
        ) if component_sizes.size else 0.0,
        "largest_edge_component_size": int(
            component_sizes.max()
        ) if component_sizes.size else 0
    })

    # --------------------------------------------------------
    # E. LAPLACIAN AND SHARPNESS
    # --------------------------------------------------------

    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_32F,
        ksize=3
    )

    features.update({
        "laplacian_variance": float(
            laplacian.var()
        ),
        "laplacian_mean_absolute": float(
            np.abs(laplacian).mean()
        ),
        "laplacian_energy": float(
            np.mean(laplacian ** 2)
        ),
        "tenengrad": float(
            np.mean(gx ** 2 + gy ** 2)
        )
    })

    # Brenner focus measure

    horizontal_difference = (
        gray[:, 2:] - gray[:, :-2]
    )

    vertical_difference = (
        gray[2:, :] - gray[:-2, :]
    )

    features.update({
        "brenner_horizontal": float(
            np.mean(horizontal_difference ** 2)
        ),
        "brenner_vertical": float(
            np.mean(vertical_difference ** 2)
        ),
        "brenner_combined": float(
            (
                np.mean(horizontal_difference ** 2)
                + np.mean(vertical_difference ** 2)
            ) / 2
        )
    })

    # --------------------------------------------------------
    # F. LOCAL CONTRAST
    # --------------------------------------------------------

    local_mean = uniform_filter(
        gray,
        size=local_window,
        mode="reflect"
    )

    local_square_mean = uniform_filter(
        gray ** 2,
        size=local_window,
        mode="reflect"
    )

    local_variance = np.maximum(
        local_square_mean - local_mean ** 2,
        0
    )

    local_std = np.sqrt(local_variance)

    features.update(
        spatial_summary(
            local_std,
            "local_contrast"
        )
    )

    features.update({
        "low_local_contrast_ratio": float(
            np.mean(local_std <= 0.01)
        ),
        "high_local_contrast_ratio": float(
            np.mean(local_std >= 0.1)
        )
    })

    # --------------------------------------------------------
    # G. SPATIAL AUTOCORRELATION
    # --------------------------------------------------------

    features.update({
        "autocorrelation_horizontal_lag1":
            spatial_correlation(
                gray[:, :-1],
                gray[:, 1:]
            ),

        "autocorrelation_vertical_lag1":
            spatial_correlation(
                gray[:-1, :],
                gray[1:, :]
            ),

        "autocorrelation_diagonal_lag1":
            spatial_correlation(
                gray[:-1, :-1],
                gray[1:, 1:]
            ),

        "autocorrelation_horizontal_lag2":
            spatial_correlation(
                gray[:, :-2],
                gray[:, 2:]
            ),

        "autocorrelation_vertical_lag2":
            spatial_correlation(
                gray[:-2, :],
                gray[2:, :]
            )
    })

    # --------------------------------------------------------
    # H. GLCM TEXTURE ANALYSIS
    # --------------------------------------------------------

    # Quantization is used only for GLCM.
    # Native image dimensions remain unchanged.

    quantized = (
        gray_u8.astype(np.uint16)
        * glcm_levels // 256
    ).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=glcm_distances,
        angles=np.deg2rad(glcm_angles),
        levels=glcm_levels,
        symmetric=True,
        normed=True
    )

    glcm_properties = [
        "contrast",
        "dissimilarity",
        "homogeneity",
        "ASM",
        "energy",
        "correlation"
    ]

    for prop in glcm_properties:

        values = graycoprops(
            glcm,
            prop
        )

        name = prop.lower()

        features.update({
            f"glcm_{name}_mean":
                float(values.mean()),
            f"glcm_{name}_std":
                float(values.std()),
            f"glcm_{name}_min":
                float(values.min()),
            f"glcm_{name}_max":
                float(values.max())
        })

        for i, distance in enumerate(glcm_distances):

            features[
                f"glcm_{name}_distance_{distance}"
            ] = float(values[i, :].mean())

        for j, angle in enumerate(glcm_angles):

            features[
                f"glcm_{name}_angle_{angle}"
            ] = float(values[:, j].mean())

    glcm_entropies = []

    for i in range(len(glcm_distances)):

        for j in range(len(glcm_angles)):

            glcm_entropies.append(
                probability_entropy(
                    glcm[:, :, i, j].ravel()
                )
            )

    features.update({
        "glcm_entropy_mean": float(
            np.mean(glcm_entropies)
        ),
        "glcm_entropy_std": float(
            np.std(glcm_entropies)
        )
    })

    # --------------------------------------------------------
    # I. LOCAL BINARY PATTERNS
    # --------------------------------------------------------

    lbp = local_binary_pattern(
        gray_u8,
        P=lbp_points,
        R=lbp_radius,
        method="uniform"
    )

    # Exclude border pixels affected by LBP padding.

    border = int(np.ceil(lbp_radius))

    lbp_valid = lbp[
        border:-border,
        border:-border
    ]

    lbp_hist = np.bincount(
        lbp_valid.astype(np.int64).ravel(),
        minlength=lbp_points + 2
    ).astype(np.float64)

    lbp_probs = lbp_hist / lbp_hist.sum()

    for i, probability in enumerate(lbp_probs):

        features[
            f"lbp_bin_{i}"
        ] = float(probability)

    features.update({
        "lbp_entropy":
            probability_entropy(lbp_probs),
        "lbp_uniform_ratio": float(
            lbp_probs[:-1].sum()
        ),
        "lbp_nonuniform_ratio": float(
            lbp_probs[-1]
        ),
        "lbp_energy": float(
            np.sum(lbp_probs ** 2)
        )
    })

    # --------------------------------------------------------
    # J. STRUCTURE TENSOR
    # --------------------------------------------------------

    jxx = gaussian_filter(
        gx ** 2,
        sigma=tensor_sigma
    )

    jyy = gaussian_filter(
        gy ** 2,
        sigma=tensor_sigma
    )

    jxy = gaussian_filter(
        gx * gy,
        sigma=tensor_sigma
    )

    trace = jxx + jyy

    discriminant = np.sqrt(
        np.maximum(
            (jxx - jyy) ** 2 + 4 * jxy ** 2,
            0
        )
    )

    lambda_1 = np.maximum(
        (trace + discriminant) / 2,
        0
    )

    lambda_2 = np.maximum(
        (trace - discriminant) / 2,
        0
    )

    coherence = np.clip(
        (lambda_1 - lambda_2)
        / (lambda_1 + lambda_2 + EPS),
        0, 1
    )

    features.update(
        spatial_summary(
            coherence,
            "structure_coherence"
        )
    )

    features.update({
        "structure_tensor_energy": float(
            trace.mean()
        ),
        "structure_lambda1_mean": float(
            lambda_1.mean()
        ),
        "structure_lambda2_mean": float(
            lambda_2.mean()
        ),
        "high_coherence_ratio": float(
            np.mean(coherence >= 0.8)
        ),
        "energy_weighted_coherence": (
            float(
                np.sum(coherence * trace)
                / np.sum(trace)
            )
            if np.sum(trace) > EPS
            else None
        )
    })

    return features


# ============================================================

# %% Original notebook cell 187
# 4. FEATURE SCHEMA VALIDATION
# ============================================================

test_native = np.tile(
    np.arange(32, dtype=np.uint8) * 8,
    (32, 1)
)

test_rgb, test_gray = image_color_spaces(
    test_native,
    "L"
)

test_spatial_features = extract_spatial_features(
    test_native,
    "L",
    test_rgb,
    test_gray,
    **SPATIAL_PARAMETERS
)

EXPECTED_SPATIAL_KEYS = set(
    test_spatial_features.keys()
)

EXPECTED_SPATIAL_COUNT = len(
    EXPECTED_SPATIAL_KEYS
)

assert valid_feature_record(
    test_spatial_features,
    expected_count=EXPECTED_SPATIAL_COUNT,
    expected_keys=EXPECTED_SPATIAL_KEYS
)

assert EXPECTED_SPATIAL_COUNT == 133

print("\nSPATIAL FEATURE SCHEMA")
print("Expected features:", EXPECTED_SPATIAL_COUNT)

display(
    pd.DataFrame(
        test_spatial_features.items(),
        columns=["feature", "test_value"]
    ).head(20)
)


# ============================================================
# 5. CACHE-AWARE SPATIAL WORKER
# ============================================================

def spatial_worker(row):

    path = Path(row["image_path"])

    features = cached_image_features(
        path,
        SPATIAL_STAGE,
        extract_spatial_features,
        parameters=SPATIAL_PARAMETERS,
        expected_count=EXPECTED_SPATIAL_COUNT,
        expected_keys=EXPECTED_SPATIAL_KEYS
    ).copy()

    features["image_path"] = str(path)

    return features


# ============================================================

# %% Original notebook cell 188
# 6. REPRESENTATIVE IMAGE VALIDATION
# ============================================================

spatial_test_df = sequential_image_map(
    ip_samples_df,
    spatial_worker,
    description="Testing spatial features"
)

assert len(spatial_test_df) == 12

if not spatial_test_df["status"].eq("OK").all():

    display(
        spatial_test_df.loc[
            spatial_test_df["status"].ne("OK")
        ]
    )

    raise RuntimeError(
        "Representative spatial tests failed."
    )

display(
    spatial_test_df[[
        "dataset",
        "condition_normalized",
        "shannon_entropy",
        "gradient_magnitude_mean",
        "canny_edge_density",
        "laplacian_variance",
        "glcm_contrast_mean",
        "lbp_entropy",
        "structure_coherence_mean"
    ]]
)

print("All representative spatial tests passed.")


# ============================================================
# 7. FULL DATASET FEATURE EXTRACTION
# ============================================================

cache_before = CACHE_STATS.copy()

start = time.perf_counter()

spatial_features_df = load_or_extract_features(
    frame=ip_benchmark_df,
    worker=spatial_worker,
    stage=SPATIAL_STAGE,
    extractor=extract_spatial_features,
    parameters=SPATIAL_PARAMETERS,
    expected_keys=EXPECTED_SPATIAL_KEYS,
    description="Extracting spatial features"
)
elapsed_seconds = time.perf_counter() - start

cache_delta = {
    key: CACHE_STATS[key] - cache_before[key]
    for key in CACHE_STATS
}

spatial_failed_df = spatial_features_df.loc[
    spatial_features_df["status"].ne("OK")
].copy()

save_pixel_table(
    spatial_failed_df,
    IP_TABLES_DIR / "025_spatial_processing_errors.csv"
)

if not spatial_failed_df.empty:

    display(spatial_failed_df.head(20))

    raise RuntimeError(
        f"{len(spatial_failed_df)} spatial records failed."
    )

assert len(spatial_features_df) == 7360

assert not spatial_features_df.duplicated(
    IP_KEYS
).any()

assert EXPECTED_SPATIAL_KEYS.issubset(
    spatial_features_df.columns
)


# ============================================================

# %% Original notebook cell 189
# 8. FEATURE QUALITY VALIDATION
# ============================================================

spatial_ratio_columns = [
    column
    for column in EXPECTED_SPATIAL_KEYS
    if column.endswith("_ratio")
    or column.endswith("_density")
]

for column in spatial_ratio_columns:

    assert spatial_features_df[column].between(
        0, 1
    ).all(), column

assert spatial_features_df[
    "shannon_entropy"
].between(
    0, 8.000001
).all()

assert spatial_features_df[
    "normalized_entropy"
].between(
    0, 1.000001
).all()

assert spatial_features_df[
    "laplacian_variance"
].ge(0).all()

assert spatial_features_df[
    "gradient_energy"
].ge(0).all()

assert spatial_features_df[
    "structure_coherence_mean"
].between(0, 1).all()

lbp_columns = [
    f"lbp_bin_{i}"
    for i in range(
        SPATIAL_PARAMETERS["lbp_points"] + 2
    )
]

assert np.allclose(
    spatial_features_df[lbp_columns].sum(axis=1),
    1
)

spatial_numeric_columns = (
    spatial_features_df
    .select_dtypes(include=np.number)
    .columns
)

assert not np.isinf(
    spatial_features_df[
        spatial_numeric_columns
    ].to_numpy()
).any()

spatial_quality_df = pd.DataFrame([
    {
        "feature": feature,
        "valid_values": int(
            spatial_features_df[feature].notna().sum()
        ),
        "missing_values": int(
            spatial_features_df[feature].isna().sum()
        ),
        "unique_values": int(
            spatial_features_df[feature].nunique()
        ),
        "is_constant": bool(
            spatial_features_df[feature].nunique() <= 1
        )
    }
    for feature in sorted(EXPECTED_SPATIAL_KEYS)
])

save_pixel_table(
    spatial_quality_df,
    IP_TABLES_DIR / "027_spatial_feature_quality.csv"
)

print("\nSpatial feature quality verified.")


# ============================================================

# %% Original notebook cell 190
# 9. HUMAN AND PIXEL BENCHMARK INTEGRATION
# ============================================================

spatial_benchmark_df = pixel_benchmark_df.merge(
    spatial_features_df.drop(
        columns=[
            "image_path",
            "status",
            "error"
        ]
    ),
    on=IP_KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

assert len(spatial_benchmark_df) == 7360

assert spatial_benchmark_df[
    "_merge"
].eq("both").all()

spatial_benchmark_df = (
    spatial_benchmark_df.drop(columns="_merge")
)

assert spatial_benchmark_df[
    "human_trials"
].sum() == 29440

assert spatial_benchmark_df[
    "correct_responses"
].sum() == 17069

assert EXPECTED_PIXEL_KEYS.issubset(
    spatial_benchmark_df.columns
)

assert EXPECTED_SPATIAL_KEYS.issubset(
    spatial_benchmark_df.columns
)


# ============================================================
# 10. SAVE FEATURE TABLES
# ============================================================

save_pixel_table(
    spatial_features_df,
    SPATIAL_DATA_PATH
)

save_pixel_table(
    spatial_benchmark_df,
    SPATIAL_BENCHMARK_PATH
)

assert pd.read_csv(
    SPATIAL_DATA_PATH
).shape == spatial_features_df.shape

assert pd.read_csv(
    SPATIAL_BENCHMARK_PATH
).shape == spatial_benchmark_df.shape


# ============================================================
# 11. SPATIAL READINESS REPORT
# ============================================================

spatial_readiness = {
    "spatial_extraction_ready": True,
    "images": int(len(spatial_features_df)),
    "spatial_features_per_image":
        EXPECTED_SPATIAL_COUNT,
    "pixel_features_preserved":
        len(EXPECTED_PIXEL_KEYS),
    "combined_feature_count":
        len(EXPECTED_PIXEL_KEYS | EXPECTED_SPATIAL_KEYS),
    "datasets": int(
        spatial_benchmark_df["dataset"].nunique()
    ),
    "categories": int(
        spatial_benchmark_df["category"].nunique()
    ),
    "human_trials": int(
        spatial_benchmark_df["human_trials"].sum()
    ),
    "failed_images": len(spatial_failed_df),
    "cache_hits": cache_delta["hits"],
    "cache_misses": cache_delta["misses"],
    "invalid_cache_records": cache_delta["invalid"],
    "cache_writes": cache_delta["writes"],
    "resize_applied": False,
    "per_image_normalization": False,
    "glcm_quantization_levels":
        SPATIAL_PARAMETERS["glcm_levels"],
    "parameters": SPATIAL_PARAMETERS,
    "elapsed_seconds": round(elapsed_seconds, 2),
    "next_phase": "Spatial feature statistical analysis"
}

SPATIAL_READINESS_PATH = (
    IMAGE_PROCESSING_DIR
    / "spatial_extraction_readiness.json"
)

SPATIAL_READINESS_PATH.write_text(
    json.dumps(
        spatial_readiness,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


# ============================================================

# %% Original notebook cell 191
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("SPATIAL FEATURE EXTRACTION SUMMARY")
print("=" * 65)

for key, value in spatial_readiness.items():

    if key != "parameters":
        print(f"{key:<35}: {value}")

display(
    spatial_benchmark_df[[
        "dataset",
        "category",
        "condition_normalized",
        "shannon_entropy",
        "gradient_magnitude_mean",
        "canny_edge_density",
        "laplacian_variance",
        "glcm_contrast_mean",
        "lbp_entropy",
        "structure_coherence_mean",
        "human_accuracy_pct"
    ]].head(10)
)

print("\n✓ Spatial features extracted.")
print("✓ Pixel features preserved.")
print("✓ Human benchmark integrated.")
print("✓ Original image dimensions preserved.")
print("✓ Spatial feature tables saved.")

print("\nNEXT: Spatial Feature Statistical Analysis")
print("=" * 65)
