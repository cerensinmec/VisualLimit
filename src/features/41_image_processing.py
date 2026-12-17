# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 143

# ============================================================
# 41 — IMAGE PROCESSING ENVIRONMENT
# VisualLimit
# ============================================================

import os
import io
import json
import hashlib
import platform
import time

from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import cv2
import scipy
import skimage
import matplotlib.pyplot as plt

from PIL import Image
from tqdm.auto import tqdm
from IPython.display import display


# ============================================================
# 1. EDA READINESS VALIDATION
# ============================================================

PROJECT_DIR = Path(str(__import__("os").environ.get("VISUALLIMIT_PROJECT_DIR", "/content/drive/MyDrive/VisualLimit")))

EDA_DIR = PROJECT_DIR / "results" / "eda"
EDA_READINESS_PATH = EDA_DIR / "eda_readiness.json"

with EDA_READINESS_PATH.open("r", encoding="utf-8") as f:
    eda_readiness = json.load(f)

assert eda_readiness.get("eda_ready") is True
assert eda_readiness.get("benchmark_valid") is True

print("✓ EDA readiness verified.")
print("✓ Human benchmark verified.")


# ============================================================
# 2. DIRECTORY STRUCTURE
# ============================================================

IMAGE_PROCESSING_DIR = PROJECT_DIR / "results" / "image_processing"
SPECTRAL_DIR = PROJECT_DIR / "results" / "spectral"

IP_TABLES_DIR = IMAGE_PROCESSING_DIR / "tables"
IP_FIGURES_DIR = IMAGE_PROCESSING_DIR / "figures"

SPECTRAL_TABLES_DIR = SPECTRAL_DIR / "tables"
SPECTRAL_FIGURES_DIR = SPECTRAL_DIR / "figures"

FEATURE_CACHE_DIR = PROJECT_DIR / "data" / "feature_cache"

for folder in [
    IP_TABLES_DIR,
    IP_FIGURES_DIR,
    SPECTRAL_TABLES_DIR,
    SPECTRAL_FIGURES_DIR,
    FEATURE_CACHE_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

print("✓ Directory structure ready.")


# ============================================================

# %% Original notebook cell 144
# 3. HUMAN BENCHMARK
# ============================================================

IP_KEYS = [
    "dataset",
    "source_id",
    "condition_normalized",
    "category"
]

HUMAN_BENCHMARK_PATH = (
    EDA_DIR / "tables" / "114_human_image_benchmark.csv"
)

ip_benchmark_df = pd.read_csv(
    HUMAN_BENCHMARK_PATH,
    dtype={
        "dataset": str,
        "source_id": str,
        "condition_normalized": str,
        "category": str,
        "image_path": str
    }
)

required_columns = IP_KEYS + [
    "image_path",
    "human_trials",
    "correct_responses",
    "human_accuracy"
]

assert set(required_columns).issubset(ip_benchmark_df.columns)
assert len(ip_benchmark_df) == 7360
assert not ip_benchmark_df[required_columns].isna().any().any()
assert not ip_benchmark_df.duplicated(IP_KEYS).any()
assert not ip_benchmark_df["image_path"].duplicated().any()

assert ip_benchmark_df["human_trials"].eq(4).all()
assert ip_benchmark_df["human_trials"].sum() == 29440
assert ip_benchmark_df["correct_responses"].sum() == 17069

assert ip_benchmark_df["human_accuracy"].between(0, 1).all()

assert np.allclose(
    ip_benchmark_df["human_accuracy"],
    ip_benchmark_df["correct_responses"]
    / ip_benchmark_df["human_trials"]
)

DATASET_ORDER = [
    "contrast",
    "low-pass",
    "high-pass",
    "uniform-noise",
    "phase-scrambling",
    "power-equalisation"
]

CONDITION_ORDER = {
    "contrast": [
        "c100", "c50", "c30", "c15",
        "c10", "c05", "c03", "c01"
    ],
    "low-pass": [
        "0", "1", "3", "5", "7", "10", "15", "40"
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
        "0", "30", "60", "90", "120", "150", "180"
    ],
    "power-equalisation": [
        "0", "pow"
    ]
}

assert set(ip_benchmark_df["dataset"]) == set(DATASET_ORDER)

for dataset, conditions in CONDITION_ORDER.items():

    observed = set(
        ip_benchmark_df.loc[
            ip_benchmark_df["dataset"].eq(dataset),
            "condition_normalized"
        ]
    )

    assert observed == set(conditions), dataset

SEED = 42

print("✓ Benchmark loaded successfully.")


# ============================================================

# %% Original notebook cell 145
# 4. PROCESSING CONFIGURATION
# ============================================================

IP_WORKERS = 1

cv2.setNumThreads(1)

# Preserve the original cache identity.
FEATURE_SCHEMA_VERSION = "1.0"

IP_VERSIONS = {
    package: version(package)
    for package in [
        "numpy",
        "scipy",
        "scikit-image",
        "Pillow"
    ]
}

IP_VERSIONS["opencv"] = cv2.__version__
IP_VERSIONS["python"] = platform.python_version()

CACHE_STATS = {
    "hits": 0,
    "misses": 0,
    "invalid": 0,
    "writes": 0
}

print("\nPROCESSING CONFIGURATION")
print("Processing mode: Sequential")
print("Workers:", IP_WORKERS)

for package, package_version in IP_VERSIONS.items():
    print(f"{package:<20}: {package_version}")


# ============================================================
# 5. NATIVE IMAGE LOADER
# ============================================================

def read_image_native(path):

    path = Path(path)

    raw = path.read_bytes()

    with Image.open(io.BytesIO(raw)) as image:
        mode = image.mode

        if mode not in ("L", "RGB"):
            raise ValueError(
                f"Unsupported image mode: {mode} | {path}"
            )

        native = np.array(image)

    if native.dtype != np.uint8:
        raise ValueError(
            f"Unsupported image dtype: {native.dtype}"
        )

    if native.size == 0:
        raise ValueError(f"Empty image: {path}")

    if mode == "L" and native.ndim != 2:
        raise ValueError(f"Invalid grayscale shape: {path}")

    if mode == "RGB" and (
        native.ndim != 3 or native.shape[2] != 3
    ):
        raise ValueError(f"Invalid RGB shape: {path}")

    return native, mode


# ============================================================

# %% Original notebook cell 146
# 6. COLOR SPACE CONVERSION
# ============================================================

LUMA_WEIGHTS = np.array(
    [0.299, 0.587, 0.114],
    dtype=np.float32
)


def image_color_spaces(native, mode):

    if mode == "L":

        gray = native.astype(np.float32) / 255.0

        rgb = np.repeat(
            gray[..., None],
            3,
            axis=2
        )

    elif mode == "RGB":

        rgb = native.astype(np.float32) / 255.0

        gray = np.sum(
            rgb * LUMA_WEIGHTS,
            axis=2,
            dtype=np.float32
        )

    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return rgb, gray.astype(np.float32, copy=False)


# ============================================================
# 7. CACHE IDENTITY
# ============================================================

def feature_cache_key(path, stage, parameters=None):

    path = Path(path)
    file_stat = path.stat()

    payload = {
        "path": str(path),
        "size": file_stat.st_size,
        "mtime_ns": file_stat.st_mtime_ns,
        "stage": stage,
        "schema": FEATURE_SCHEMA_VERSION,
        "versions": IP_VERSIONS,
        "parameters": parameters or {}
    }

    serialized = json.dumps(
        payload,
        sort_keys=True
    ).encode("utf-8")

    return hashlib.sha256(serialized).hexdigest()


# ============================================================
# 8. CACHE VALIDATION
# ============================================================

def valid_feature_record(
    features,
    expected_count=None,
    expected_keys=None
):

    if not isinstance(features, dict):
        return False

    if expected_count is not None:
        if len(features) != expected_count:
            return False

    if expected_keys is not None:
        if set(features) != set(expected_keys):
            return False

    for value in features.values():

        if isinstance(value, float):
            if not np.isfinite(value):
                return False

    return True


# ============================================================

# %% Original notebook cell 147
# 9. CACHE-AWARE FEATURE EXTRACTION
# ============================================================

def cached_image_features(
    path,
    stage,
    extractor,
    parameters=None,
    expected_count=None,
    expected_keys=None
):

    path = Path(path)
    parameters = parameters or {}

    key = feature_cache_key(
        path,
        stage,
        parameters
    )

    target = FEATURE_CACHE_DIR / f"{key}.json"

    if target.is_file():

        try:

            with target.open("r", encoding="utf-8") as f:
                record = json.load(f)

            features = record.get("features")

            if (
                record.get("key") == key
                and valid_feature_record(
                    features,
                    expected_count,
                    expected_keys
                )
            ):

                CACHE_STATS["hits"] += 1
                return features

            CACHE_STATS["invalid"] += 1

        except (OSError, ValueError, TypeError, AttributeError):

            CACHE_STATS["invalid"] += 1

    CACHE_STATS["misses"] += 1

    native, mode = read_image_native(path)
    rgb, gray = image_color_spaces(native, mode)

    features = extractor(
        native,
        mode,
        rgb,
        gray,
        **parameters
    )

    if not valid_feature_record(
        features,
        expected_count,
        expected_keys
    ):
        raise ValueError(
            f"Invalid extracted features: {path}"
        )

    record = {
        "key": key,
        "features": features
    }

    temporary_path = target.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(record, allow_nan=False),
        encoding="utf-8"
    )

    temporary_path.replace(target)

    CACHE_STATS["writes"] += 1

    return features


# ============================================================

# %% Original notebook cell 148
# 10. SEQUENTIAL IMAGE PROCESSING
# ============================================================

def sequential_image_map(
    frame,
    worker,
    description="Image processing"
):

    assert not frame["image_path"].duplicated().any()

    results = []
    records = frame.to_dict("records")

    progress = tqdm(
        records,
        total=len(records),
        desc=description
    )

    for index, row in enumerate(progress):

        identifiers = {
            key: row[key]
            for key in IP_KEYS
        }

        path = Path(row["image_path"])

        if index % 25 == 0:
            progress.set_postfix_str(
                path.name[:45],
                refresh=False
            )

        try:

            features = worker(row)

            results.append({
                **features,
                **identifiers,
                "status": "OK",
                "error": None
            })

        except Exception as exc:

            results.append({
                **identifiers,
                "image_path": str(path),
                "status": "FAILED",
                "error": f"{type(exc).__name__}: {exc}"
            })

            tqdm.write(
                f"FAILED: {path.name} | {exc}"
            )

    result_df = pd.DataFrame(results)

    assert len(result_df) == len(frame)
    assert not result_df.duplicated(IP_KEYS).any()

    return result_df


# Compatibility with previous notebook functions.
# No threads or parallel execution are used.

parallel_image_map = sequential_image_map


# ============================================================

# %% Original notebook cell 150
# ============================================================
# 11. VALIDATED BULK FEATURE CHECKPOINTS
# ============================================================

import hashlib
import inspect
import json
import time
import uuid

from pathlib import Path

CHECKPOINT_DIR = (
    PROJECT_DIR / "data" / "bulk_feature_checkpoints"
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BULK_CHECKPOINT_VERSION = "1.0"

BULK_CHECKPOINT_STATS = {
    "hits": 0,
    "misses": 0,
    "invalid": 0,
    "writes": 0
}


# ------------------------------------------------------------
# 11.1 CHECKPOINT SIGNATURE
# ------------------------------------------------------------

def bulk_checkpoint_signature(
    frame,
    stage,
    extractor,
    worker,
    parameters,
    expected_keys
):

    image_records = []

    ordered_frame = frame.sort_values(IP_KEYS)

    for row in ordered_frame[
        IP_KEYS + ["image_path"]
    ].to_dict("records"):

        path = Path(row["image_path"])
        stat = path.stat()

        image_records.append({
            **{
                key: str(value)
                for key, value in row.items()
            },
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns
        })

    payload = {
        "bulk_version": BULK_CHECKPOINT_VERSION,
        "feature_schema": FEATURE_SCHEMA_VERSION,
        "stage": stage,
        "parameters": parameters or {},
        "expected_keys": sorted(expected_keys),
        "versions": IP_VERSIONS,
        "extractor": inspect.getsource(extractor),
        "worker": inspect.getsource(worker),
        "native_loader": inspect.getsource(
            read_image_native
        ),
        "color_conversion": inspect.getsource(
            image_color_spaces
        ),
        "images": image_records
    }

    encoded = json.dumps(
        payload,
        sort_keys=True,
        default=str
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


# ------------------------------------------------------------
# 11.2 FEATURE TABLE VALIDATION
# ------------------------------------------------------------

def validate_bulk_features(
    features,
    benchmark,
    expected_keys
):

    identity_columns = IP_KEYS + ["image_path"]

    required_columns = (
        set(identity_columns)
        | set(expected_keys)
        | {"status", "error"}
    )

    assert required_columns.issubset(
        features.columns
    )

    assert len(features) == len(benchmark)

    assert not features.duplicated(IP_KEYS).any()

    assert features["status"].eq("OK").all()

    expected_identity = (
        benchmark[identity_columns]
        .sort_values(IP_KEYS)
        .reset_index(drop=True)
        .astype(str)
    )

    actual_identity = (
        features[identity_columns]
        .sort_values(IP_KEYS)
        .reset_index(drop=True)
        .astype(str)
    )

    pd.testing.assert_frame_equal(
        expected_identity,
        actual_identity
    )

    metadata_keys = {
        "resolution",
        "native_mode",
        "native_dtype"
    }

    numeric_keys = sorted(
        set(expected_keys) - metadata_keys
    )

    numeric = features[numeric_keys].apply(
        pd.to_numeric,
        errors="raise"
    )

    assert np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all()

    for key in set(expected_keys) & metadata_keys:

        assert features[key].notna().all()

    return True


# ------------------------------------------------------------
# 11.3 FILE INTEGRITY
# ------------------------------------------------------------

def checkpoint_file_hash(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


# ------------------------------------------------------------
# 11.4 SAVE CHECKPOINT
# ------------------------------------------------------------

def save_bulk_checkpoint(
    features,
    benchmark,
    stage,
    extractor,
    worker,
    parameters,
    expected_keys
):

    validate_bulk_features(
        features,
        benchmark,
        expected_keys
    )

    signature = bulk_checkpoint_signature(
        benchmark,
        stage,
        extractor,
        worker,
        parameters,
        expected_keys
    )

    target = CHECKPOINT_DIR / f"{stage}.parquet"

    manifest_path = (
        CHECKPOINT_DIR / f"{stage}.json"
    )

    unique_id = uuid.uuid4().hex

    temporary_data = (
        CHECKPOINT_DIR
        / f"{stage}_{unique_id}.tmp.parquet"
    )

    temporary_manifest = (
        CHECKPOINT_DIR
        / f"{stage}_{unique_id}.tmp.json"
    )

    try:

        features.to_parquet(
            temporary_data,
            engine="pyarrow",
            compression="snappy",
            index=False
        )

        restored = pd.read_parquet(
            temporary_data,
            engine="pyarrow"
        )

        pd.testing.assert_frame_equal(
            features.reset_index(drop=True),
            restored.reset_index(drop=True),
            check_dtype=True,
            check_exact=True
        )

        manifest = {
            "signature": signature,
            "stage": stage,
            "rows": len(features),
            "columns": features.columns.tolist(),
            "feature_count": len(expected_keys),
            "sha256": checkpoint_file_hash(
                temporary_data
            )
        }

        temporary_manifest.write_text(
            json.dumps(
                manifest,
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        temporary_data.replace(target)

        temporary_manifest.replace(
            manifest_path
        )

    finally:

        temporary_data.unlink(missing_ok=True)

        temporary_manifest.unlink(
            missing_ok=True
        )

    BULK_CHECKPOINT_STATS["writes"] += 1

    print(
        f"Checkpoint saved: {stage} | "
        f"{target.stat().st_size / 1024**2:.2f} MB"
    )


# ------------------------------------------------------------
# 11.5 LOAD AND VALIDATE CHECKPOINT
# ------------------------------------------------------------

def load_bulk_checkpoint(
    benchmark,
    stage,
    extractor,
    worker,
    parameters,
    expected_keys
):

    target = CHECKPOINT_DIR / f"{stage}.parquet"

    manifest_path = (
        CHECKPOINT_DIR / f"{stage}.json"
    )

    if not target.is_file() or not manifest_path.is_file():

        BULK_CHECKPOINT_STATS["misses"] += 1

        return None

    try:

        manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )

        signature = bulk_checkpoint_signature(
            benchmark,
            stage,
            extractor,
            worker,
            parameters,
            expected_keys
        )

        if manifest["signature"] != signature:

            raise ValueError(
                "Checkpoint signature changed."
            )

        if manifest["sha256"] != checkpoint_file_hash(
            target
        ):

            raise ValueError(
                "Checkpoint integrity check failed."
            )

        features = pd.read_parquet(
            target,
            engine="pyarrow"
        )

        assert len(features) == manifest["rows"]

        assert (
            features.columns.tolist()
            == manifest["columns"]
        )

        assert (
            manifest["feature_count"]
            == len(expected_keys)
        )

        validate_bulk_features(
            features,
            benchmark,
            expected_keys
        )

        BULK_CHECKPOINT_STATS["hits"] += 1

        print(f"Bulk checkpoint HIT: {stage}")

        return features

    except Exception as exc:

        BULK_CHECKPOINT_STATS["invalid"] += 1

        print(
            f"Checkpoint rejected: {stage} | "
            f"{type(exc).__name__}: {exc}"
        )

        return None


# ------------------------------------------------------------
# 11.6 CACHE-AWARE PROCESSING
# ------------------------------------------------------------

def load_or_extract_features(
    frame,
    worker,
    stage,
    extractor,
    parameters,
    expected_keys,
    description
):

    features = load_bulk_checkpoint(
        benchmark=frame,
        stage=stage,
        extractor=extractor,
        worker=worker,
        parameters=parameters,
        expected_keys=expected_keys
    )

    if features is not None:

        return features

    print(
        f"Using image-level cache: {stage}"
    )

    features = sequential_image_map(
        frame,
        worker,
        description=description
    )

    validate_bulk_features(
        features,
        frame,
        expected_keys
    )

    save_bulk_checkpoint(
        features=features,
        benchmark=frame,
        stage=stage,
        extractor=extractor,
        worker=worker,
        parameters=parameters,
        expected_keys=expected_keys
    )

    return features


# ------------------------------------------------------------
# 11.7 ENVIRONMENT VALIDATION
# ------------------------------------------------------------

import pyarrow

print("=" * 65)
print("BULK FEATURE CHECKPOINT ENVIRONMENT")
print("=" * 65)

print("Checkpoint directory:", CHECKPOINT_DIR)
print("Checkpoint format: Parquet")
print("Compression: Snappy")
print("Integrity verification: SHA-256")
print("PyArrow version:", pyarrow.__version__)

print("\nBulk checkpoint functions ready.")

# %% Original notebook cell 151
# 11. REPRESENTATIVE SAMPLE SELECTION
# ============================================================

samples = []

for dataset in DATASET_ORDER:

    selected_conditions = [
        ("Reference", CONDITION_ORDER[dataset][0]),
        ("Final", CONDITION_ORDER[dataset][-1])
    ]

    for condition_role, condition in selected_conditions:

        group = ip_benchmark_df.loc[
            ip_benchmark_df["dataset"].eq(dataset)
            & ip_benchmark_df["condition_normalized"].eq(
                condition
            )
        ]

        assert not group.empty

        sample = (
            group
            .sort_values(IP_KEYS)
            .sample(1, random_state=SEED)
            .copy()
        )

        sample["condition_role"] = condition_role

        samples.append(sample)

ip_samples_df = pd.concat(
    samples,
    ignore_index=True
)

assert len(ip_samples_df) == 12
assert ip_samples_df["dataset"].nunique() == 6
assert not ip_samples_df.duplicated(IP_KEYS).any()


# ============================================================
# 12. ENVIRONMENT VALIDATION
# ============================================================

checks = []

for row in tqdm(
    ip_samples_df.to_dict("records"),
    desc="Validating image environment"
):

    path = Path(row["image_path"])

    start = time.perf_counter()

    result = {
        **{key: row[key] for key in IP_KEYS},
        "image_path": str(path),
        "condition_role": row["condition_role"]
    }

    try:

        native, mode = read_image_native(path)
        rgb, gray = image_color_spaces(native, mode)

        height, width = native.shape[:2]

        assert rgb.shape == (height, width, 3)
        assert gray.shape == (height, width)

        assert np.isfinite(rgb).all()
        assert np.isfinite(gray).all()

        assert rgb.min() >= 0
        assert rgb.max() <= 1.000001

        assert gray.min() >= 0
        assert gray.max() <= 1.000001

        result.update({
            "width": width,
            "height": height,
            "native_mode": mode,
            "native_dtype": str(native.dtype),
            "gray_min": float(gray.min()),
            "gray_max": float(gray.max()),
            "gray_mean": float(gray.mean()),
            "elapsed_seconds": time.perf_counter() - start,
            "status": "OK",
            "error": None
        })

    except Exception as exc:

        result.update({
            "status": "FAILED",
            "error": f"{type(exc).__name__}: {exc}"
        })

    checks.append(result)

ip_environment_test_df = pd.DataFrame(checks)

ip_environment_test_df.to_csv(
    IP_TABLES_DIR / "001_image_environment_tests.csv",
    index=False
)

display(ip_environment_test_df)

assert len(ip_environment_test_df) == 12
assert ip_environment_test_df["status"].eq("OK").all()

print("✓ All representative image tests passed.")


# ============================================================

# %% Original notebook cell 152
# 13. REPRESENTATIVE IMAGE GALLERY
# ============================================================

fig, axes = plt.subplots(
    6, 2,
    figsize=(9, 20)
)

for row_index, dataset in enumerate(DATASET_ORDER):

    for col_index, role in enumerate(["Reference", "Final"]):

        sample = ip_samples_df.loc[
            ip_samples_df["dataset"].eq(dataset)
            & ip_samples_df["condition_role"].eq(role)
        ].iloc[0]

        native, mode = read_image_native(
            sample["image_path"]
        )

        ax = axes[row_index, col_index]

        ax.imshow(
            native,
            cmap="gray" if mode == "L" else None,
            vmin=0,
            vmax=255
        )

        ax.set_title(
            f"{dataset} — {role}\n"
            f"Condition: {sample['condition_normalized']}"
        )

        ax.axis("off")

fig.suptitle(
    "VisualLimit — Representative Native Images",
    fontsize=16,
    fontweight="bold"
)

fig.tight_layout()

for extension in ["png", "svg"]:

    fig.savefig(
        IP_FIGURES_DIR / f"001_environment_gallery.{extension}",
        dpi=150,
        bbox_inches="tight",
        facecolor="white"
    )

plt.show()
plt.close(fig)


# ============================================================
# 14. READINESS REPORT
# ============================================================

ip_readiness = {
    "environment_ready": True,
    "eda_ready": True,
    "benchmark_valid": True,
    "benchmark_images": int(len(ip_benchmark_df)),
    "human_trials": int(
        ip_benchmark_df["human_trials"].sum()
    ),
    "datasets": int(
        ip_benchmark_df["dataset"].nunique()
    ),
    "categories": int(
        ip_benchmark_df["category"].nunique()
    ),
    "tested_images": len(ip_environment_test_df),
    "successful_tests": int(
        ip_environment_test_df["status"].eq("OK").sum()
    ),
    "failed_tests": 0,
    "processing_mode": "sequential",
    "workers": IP_WORKERS,
    "versions": IP_VERSIONS,
    "feature_schema": FEATURE_SCHEMA_VERSION,
    "scaling": "Fixed uint8 / 255",
    "grayscale": "BT.601 luma on encoded RGB",
    "native_modes_supported": ["L", "RGB"],
    "resize_applied": False,
    "per_image_normalization": False,
    "cache_identity_preserved": True,
    "full_dataset_decode_validated": False,
    "next_phase": "Image dimensions, channels and pixel analysis"
}

IP_READINESS_PATH = (
    IMAGE_PROCESSING_DIR / "image_processing_readiness.json"
)

IP_READINESS_PATH.write_text(
    json.dumps(
        ip_readiness,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


# ============================================================

# %% Original notebook cell 153
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("IMAGE PROCESSING ENVIRONMENT")
print("=" * 65)

for key, value in ip_readiness.items():
    print(f"{key:<32}: {value}")

print("\n✓ Original image dimensions preserved.")
print("✓ Existing cache identity preserved.")
print("✓ Sequential processing enabled.")
print("✓ Environment validation completed.")

print("\nNEXT: Image Dimensions, Channels and Pixel Analysis")
print("=" * 65)
