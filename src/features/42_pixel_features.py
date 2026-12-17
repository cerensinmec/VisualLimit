# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 155

# ============================================================
# 42 — PIXEL FEATURE EXTRACTION
# VisualLimit
# ============================================================

import time
import json
import numpy as np
import pandas as pd

from pathlib import Path
from tqdm.auto import tqdm

assert ip_readiness["environment_ready"]
assert len(ip_benchmark_df) == 7360

PIXEL_STAGE = "pixel_features_v1"

PIXEL_DATA_PATH = (
    IP_TABLES_DIR / "002_image_pixel_features.csv"
)

PIXEL_BENCHMARK_PATH = (
    IP_TABLES_DIR / "004_pixel_human_benchmark.csv"
)

# ============================================================
# 1. PIXEL STATISTICS
# ============================================================

def safe_number(value):
    return float(value) if np.isfinite(value) else None


def pixel_statistics(array, prefix):

    values = np.asarray(
        array, dtype=np.float64
    ).ravel()

    quantiles = np.percentile(
        values, [1, 5, 25, 50, 75, 95, 99]
    )

    mean = values.mean()
    std = values.std()
    minimum = values.min()
    maximum = values.max()

    result = {
        "min": minimum,
        "max": maximum,
        "mean": mean,
        "std": std,
        "variance": values.var(),
        "p01": quantiles[0],
        "p05": quantiles[1],
        "p25": quantiles[2],
        "median": quantiles[3],
        "p75": quantiles[4],
        "p95": quantiles[5],
        "p99": quantiles[6],
        "iqr": quantiles[4] - quantiles[2],
        "dynamic_range": maximum - minimum,
        "robust_range": quantiles[6] - quantiles[0],
        "black_ratio": np.mean(values <= 1e-7),
        "white_ratio": np.mean(values >= 1 - 1e-7),
        "near_black_ratio": np.mean(values <= 0.05),
        "near_white_ratio": np.mean(values >= 0.95)
    }

    if std > 1e-10:

        centered = (values - mean) / std

        result["skewness"] = np.mean(centered ** 3)
        result["kurtosis"] = np.mean(centered ** 4) - 3

    else:

        result["skewness"] = None
        result["kurtosis"] = None

    return {
        f"{prefix}_{key}": (
            safe_number(value)
            if value is not None
            else None
        )
        for key, value in result.items()
    }


# ============================================================

# %% Original notebook cell 156
# 2. CHANNEL CORRELATION
# ============================================================

def safe_channel_correlation(a, b):

    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()

    a = a - a.mean()
    b = b - b.mean()

    denominator = np.sqrt(
        np.dot(a, a) * np.dot(b, b)
    )

    if denominator <= 1e-12:
        return None

    return float(
        np.clip(
            np.dot(a, b) / denominator,
            -1, 1
        )
    )


# ============================================================
# 3. PIXEL FEATURE EXTRACTOR
# ============================================================

def extract_pixel_features(native, mode, rgb, gray):

    height, width = native.shape[:2]

    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]

    native_channels = (
        1 if native.ndim == 2
        else native.shape[2]
    )

    assert np.isfinite(rgb).all()
    assert np.isfinite(gray).all()

    assert gray.min() >= 0
    assert gray.max() <= 1.000001

    is_achromatic = bool(
        np.array_equal(red, green)
        and np.array_equal(green, blue)
    )

    features = {
        "width": int(width),
        "height": int(height),
        "pixel_count": int(width * height),
        "aspect_ratio": float(width / height),
        "resolution": f"{width}x{height}",
        "native_mode": mode,
        "native_channels": int(native_channels),
        "native_dtype": str(native.dtype),
        "bit_depth_per_channel": int(
            native.dtype.itemsize * 8
        ),
        "decoded_size_bytes": int(native.nbytes),
        "is_native_grayscale": bool(mode == "L"),
        "is_achromatic": is_achromatic,
        "is_constant_image": bool(
            np.ptp(gray) <= 1e-7
        )
    }

    features.update(
        pixel_statistics(gray, "gray")
    )

    # Reuse identical RGB channel statistics.

    if is_achromatic:

        red_stats = pixel_statistics(red, "red")

        features.update(red_stats)

        for channel_name in ["green", "blue"]:

            features.update({
                key.replace("red_", f"{channel_name}_", 1):
                value
                for key, value in red_stats.items()
            })

    else:

        for channel_name, channel in [
            ("red", red),
            ("green", green),
            ("blue", blue)
        ]:

            features.update(
                pixel_statistics(channel, channel_name)
            )

    # Inter-channel relationships

    if is_achromatic:

        correlation = safe_channel_correlation(red, red)

        features.update({
            "red_green_correlation": correlation,
            "red_blue_correlation": correlation,
            "green_blue_correlation": correlation,
            "red_green_mae": 0.0,
            "red_blue_mae": 0.0,
            "green_blue_mae": 0.0
        })

    else:

        features.update({
            "red_green_correlation":
                safe_channel_correlation(red, green),

            "red_blue_correlation":
                safe_channel_correlation(red, blue),

            "green_blue_correlation":
                safe_channel_correlation(green, blue),

            "red_green_mae":
                float(np.mean(np.abs(red - green))),

            "red_blue_mae":
                float(np.mean(np.abs(red - blue))),

            "green_blue_mae":
                float(np.mean(np.abs(green - blue)))
        })

    # Colorfulness

    rg = red - green
    yb = 0.5 * (red + green) - blue

    features["colorfulness"] = float(
        np.sqrt(rg.var() + yb.var())
        + 0.3 * np.sqrt(
            rg.mean() ** 2 + yb.mean() ** 2
        )
    )

    # HSV properties

    hsv = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2HSV
    )

    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    features.update({
        "saturation_mean": float(saturation.mean()),
        "saturation_std": float(saturation.std()),
        "value_mean": float(value.mean()),
        "value_std": float(value.std()),
        "low_saturation_ratio": float(
            np.mean(saturation <= 0.05)
        ),
        "high_saturation_ratio": float(
            np.mean(saturation >= 0.95)
        ),
        "rgb_black_ratio": float(
            np.mean(np.all(rgb <= 1e-7, axis=2))
        ),
        "rgb_white_ratio": float(
            np.mean(np.all(rgb >= 1 - 1e-7, axis=2))
        )
    })

    return features


# ============================================================

# %% Original notebook cell 157
# 4. FEATURE SCHEMA VALIDATION
# ============================================================

test_native = np.array(
    [[0, 64], [128, 255]],
    dtype=np.uint8
)

test_rgb, test_gray = image_color_spaces(
    test_native, "L"
)

test_features = extract_pixel_features(
    test_native,
    "L",
    test_rgb,
    test_gray
)

EXPECTED_PIXEL_KEYS = set(test_features.keys())
EXPECTED_PIXEL_COUNT = len(EXPECTED_PIXEL_KEYS)

assert EXPECTED_PIXEL_COUNT == 112

print("Feature schema verified.")
print("Expected features:", EXPECTED_PIXEL_COUNT)


# ============================================================
# 5. CACHE-AWARE PIXEL WORKER
# ============================================================

def pixel_worker(row):

    path = Path(row["image_path"])

    features = cached_image_features(
        path,
        PIXEL_STAGE,
        extract_pixel_features,
        expected_count=EXPECTED_PIXEL_COUNT,
        expected_keys=EXPECTED_PIXEL_KEYS
    ).copy()

    file_size = path.stat().st_size

    features.update({
        "image_path": str(path),
        "file_size_bytes": int(file_size),
        "file_size_kb": float(file_size / 1024),
        "file_extension": path.suffix.lower()
    })

    return features


# ============================================================
# 6. FULL DATASET PROCESSING
# ============================================================

print("\n" + "=" * 65)
print("PIXEL FEATURE EXTRACTION")
print("=" * 65)

print("Images:", len(ip_benchmark_df))
print("Processing mode: Sequential")
print("Cache stage:", PIXEL_STAGE)

cache_before = CACHE_STATS.copy()

start = time.perf_counter()

pixel_features_df = load_or_extract_features(
    frame=ip_benchmark_df,
    worker=pixel_worker,
    stage=PIXEL_STAGE,
    extractor=extract_pixel_features,
    parameters={},
    expected_keys=EXPECTED_PIXEL_KEYS,
    description="Loading pixel features"
)

elapsed_seconds = time.perf_counter() - start

cache_delta = {
    key: CACHE_STATS[key] - cache_before[key]
    for key in CACHE_STATS
}

pixel_failed_df = pixel_features_df.loc[
    pixel_features_df["status"].ne("OK")
].copy()

pixel_failed_df.to_csv(
    IP_TABLES_DIR / "003_pixel_processing_errors.csv",
    index=False
)

if not pixel_failed_df.empty:

    display(pixel_failed_df.head(20))

    raise RuntimeError(
        f"{len(pixel_failed_df)} images failed."
    )

assert len(pixel_features_df) == 7360
assert not pixel_features_df.duplicated(IP_KEYS).any()

print("\nAll pixel records loaded successfully.")


# ============================================================

# %% Original notebook cell 158
# 7. FEATURE QUALITY VALIDATION
# ============================================================

assert EXPECTED_PIXEL_KEYS.issubset(
    pixel_features_df.columns
)

assert pixel_features_df["width"].gt(0).all()
assert pixel_features_df["height"].gt(0).all()

assert pixel_features_df["pixel_count"].eq(
    pixel_features_df["width"]
    * pixel_features_df["height"]
).all()

assert pixel_features_df[
    "bit_depth_per_channel"
].eq(8).all()

assert pixel_features_df[
    "native_channels"
].isin([1, 3]).all()

assert pixel_features_df[
    "file_size_bytes"
].gt(0).all()

for prefix in ["gray", "red", "green", "blue"]:

    for metric in [
        "min", "max", "mean", "median",
        "p01", "p05", "p25", "p75", "p95", "p99"
    ]:

        column = f"{prefix}_{metric}"

        assert pixel_features_df[column].between(
            -1e-7, 1.000001
        ).all(), column

    assert pixel_features_df[
        f"{prefix}_std"
    ].ge(0).all()

    assert pixel_features_df[
        f"{prefix}_min"
    ].le(
        pixel_features_df[f"{prefix}_max"]
    ).all()

    assert np.allclose(
        pixel_features_df[f"{prefix}_variance"],
        pixel_features_df[f"{prefix}_std"] ** 2
    )

ratio_columns = [
    column
    for column in pixel_features_df.columns
    if column.endswith("_ratio")
    and column != "aspect_ratio"
]

for column in ratio_columns:

    assert pixel_features_df[column].between(
        0, 1
    ).all(), column

numeric_columns = pixel_features_df.select_dtypes(
    include=np.number
).columns

assert not np.isinf(
    pixel_features_df[numeric_columns].to_numpy()
).any()

print("Pixel feature quality verified.")


# ============================================================

# %% Original notebook cell 159
# 8. HUMAN BENCHMARK INTEGRATION
# ============================================================

pixel_benchmark_df = ip_benchmark_df.merge(
    pixel_features_df.drop(
        columns=["image_path", "status", "error"],
        errors="ignore"
    ),
    on=IP_KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

assert len(pixel_benchmark_df) == 7360
assert pixel_benchmark_df["_merge"].eq("both").all()

pixel_benchmark_df = pixel_benchmark_df.drop(
    columns="_merge"
)

assert pixel_benchmark_df["human_trials"].sum() == 29440

assert pixel_benchmark_df[
    "correct_responses"
].sum() == 17069

pixel_benchmark_df["human_accuracy_pct"] = (
    pixel_benchmark_df["human_accuracy"] * 100
)

condition_rank_df = pd.DataFrame([
    {
        "dataset": dataset,
        "condition_normalized": condition,
        "pixel_condition_rank": rank,
        "pixel_condition_role": (
            "Reference" if rank == 0
            else "Final" if rank == len(conditions) - 1
            else "Intermediate"
        )
    }
    for dataset, conditions in CONDITION_ORDER.items()
    for rank, condition in enumerate(conditions)
])

pixel_benchmark_df = pixel_benchmark_df.merge(
    condition_rank_df,
    on=["dataset", "condition_normalized"],
    validate="many_to_one"
)

assert len(pixel_benchmark_df) == 7360

print("Human benchmark integration completed.")


# ============================================================
# 9. ATOMIC TABLE SAVING
# ============================================================

def save_pixel_table(frame, path):

    path = Path(path)

    temporary = path.with_suffix(".tmp")

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8"
    )

    temporary.replace(path)

    assert path.is_file()
    assert path.stat().st_size > 0


save_pixel_table(
    pixel_features_df,
    PIXEL_DATA_PATH
)

save_pixel_table(
    pixel_benchmark_df,
    PIXEL_BENCHMARK_PATH
)

assert pd.read_csv(
    PIXEL_DATA_PATH
).shape == pixel_features_df.shape

assert pd.read_csv(
    PIXEL_BENCHMARK_PATH
).shape == pixel_benchmark_df.shape


# ============================================================

# %% Original notebook cell 160
# 10. FEATURE EXTRACTION READINESS
# ============================================================

pixel_extraction_readiness = {
    "pixel_extraction_ready": True,
    "images": int(len(pixel_features_df)),
    "features_per_image": EXPECTED_PIXEL_COUNT,
    "datasets": int(
        pixel_features_df["dataset"].nunique()
    ),
    "categories": int(
        pixel_features_df["category"].nunique()
    ),
    "conditions": int(
        len(condition_rank_df)
    ),
    "human_trials": int(
        pixel_benchmark_df["human_trials"].sum()
    ),
    "failed_images": int(len(pixel_failed_df)),
    "cache_hits": int(cache_delta["hits"]),
    "cache_misses": int(cache_delta["misses"]),
    "invalid_cache_records": int(cache_delta["invalid"]),
    "cache_writes": int(cache_delta["writes"]),
    "elapsed_seconds": round(elapsed_seconds, 2),
    "resize_applied": False,
    "per_image_normalization": False,
    "human_benchmark_valid": True,
    "next_phase": "Pixel feature statistical analysis"
}

PIXEL_EXTRACTION_READINESS_PATH = (
    IMAGE_PROCESSING_DIR
    / "pixel_extraction_readiness.json"
)

PIXEL_EXTRACTION_READINESS_PATH.write_text(
    json.dumps(
        pixel_extraction_readiness,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("PIXEL FEATURE EXTRACTION SUMMARY")
print("=" * 65)

for key, value in pixel_extraction_readiness.items():
    print(f"{key:<32}: {value}")

display(
    pixel_benchmark_df[
        [
            "dataset",
            "category",
            "condition_normalized",
            "width",
            "height",
            "native_mode",
            "gray_mean",
            "gray_std",
            "colorfulness",
            "human_accuracy_pct"
        ]
    ].head(10)
)

print("\n✓ Pixel features validated.")
print("✓ Human benchmark integrated.")
print("✓ Feature tables saved.")
print("✓ Original image dimensions preserved.")

print("\nNEXT: Pixel Feature Statistical Analysis")
print("=" * 65)
