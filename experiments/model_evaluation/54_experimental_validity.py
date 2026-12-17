# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 306
# ============================================================
# EXPERIMENTAL VALIDITY AND PREPROCESSING AUDIT
# ============================================================

import hashlib
import re
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from pathlib import Path
from decimal import Decimal, InvalidOperation
from tqdm.auto import tqdm
from torchvision.transforms import functional as TF

audit_start = time.perf_counter()

# ------------------------------------------------------------
# 1. AUDIT ENVIRONMENT
# ------------------------------------------------------------

AUDIT_DIR = PROJECT_DIR / "experimental_validity_audit"
AUDIT_TABLE_DIR = AUDIT_DIR / "tables"
AUDIT_FIGURE_DIR = AUDIT_DIR / "figures"

for directory in [
    AUDIT_TABLE_DIR,
    AUDIT_FIGURE_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

audit_frame = ai_inference_df.copy()

assert len(audit_frame) == 7360

assert not audit_frame.duplicated(IP_KEYS).any()

assert audit_frame["image_path"].nunique() == 7360

assert audit_frame["human_trials"].sum() == 29440

assert audit_frame["correct_responses"].sum() == 17069

assert all(
    Path(path).is_file()
    for path in audit_frame["local_image_path"]
)

# ------------------------------------------------------------
# 2. INDEPENDENT CONDITION NORMALIZATION
# ------------------------------------------------------------

def audit_normalize_condition(value):

    value = str(value).strip().lower()

    try:
        number = Decimal(value)

        if number.is_infinite():
            return "-inf" if number.is_signed() else "inf"

        if number.is_finite():
            return format(number.normalize(), "f")

    except InvalidOperation:
        pass

    return value


# ------------------------------------------------------------
# 3. IMAGE CONTENT MEASUREMENTS
# ------------------------------------------------------------

def audit_image_measurements(rgb):

    rgb = np.asarray(rgb, dtype=np.float64)

    assert rgb.ndim == 3
    assert rgb.shape[-1] == 3
    assert np.isfinite(rgb).all()

    assert rgb.min() >= -1e-6
    assert rgb.max() <= 1 + 1e-6

    # Luminance approximation using RGB coefficients.

    gray = (
        0.299 * rgb[..., 0]
        + 0.587 * rgb[..., 1]
        + 0.114 * rgb[..., 2]
    )

    # RMS contrast: standard deviation of luminance.

    rms_contrast = float(gray.std())

    p05, p95 = np.percentile(gray, [5, 95])

    # Fourier energy excluding the DC component.

    spectrum = np.fft.fft2(
        gray - gray.mean(),
        norm="ortho"
    )

    power = np.abs(spectrum) ** 2

    fy = np.fft.fftfreq(gray.shape[0])
    fx = np.fft.fftfreq(gray.shape[1])

    radius = np.sqrt(
        fy[:, None] ** 2
        + fx[None, :] ** 2
    )

    ac_mask = radius > 0

    total_energy = float(
        power[ac_mask].sum()
    )

    high_energy = float(
        power[radius >= 0.15].sum()
    )

    high_frequency_ratio = (
        high_energy / total_energy
        if total_energy > 1e-15
        else np.nan
    )

    return {
        "mean_luminance": float(gray.mean()),
        "rms_contrast": rms_contrast,
        "robust_dynamic_range": float(p95 - p05),
        "high_frequency_ratio": high_frequency_ratio,
        "dark_pixel_ratio": float((gray <= 0.01).mean()),
        "bright_pixel_ratio": float((gray >= 0.99).mean())
    }


# ------------------------------------------------------------
# 4. IMAGE IDENTITY AND CONTENT AUDIT
# ------------------------------------------------------------

identity_records = []

for row in tqdm(
    audit_frame.itertuples(index=False),
    total=len(audit_frame),
    desc="Auditing image identity"
):

    original_path = Path(row.image_path)
    local_path = Path(row.local_image_path)

    parts = original_path.stem.split("_")

    source_match = re.search(
        r"n\d{8}_\d+$",
        original_path.stem
    )

    assert len(parts) >= 8
    assert source_match is not None

    file_condition = audit_normalize_condition(
        parts[3]
    )

    file_category = parts[4]

    file_source = source_match.group()

    local_hash = hashlib.sha256(
        local_path.read_bytes()
    ).hexdigest()

    with Image.open(local_path) as image:

        native_mode = image.mode

        rgb = np.asarray(
            image.convert("RGB"),
            dtype=np.uint8
        )

    # Include shape to prevent ambiguous pixel hashes.

    pixel_hash = hashlib.sha256(
        str(rgb.shape).encode("utf-8")
        + rgb.tobytes()
    ).hexdigest()

    measurements = audit_image_measurements(
        rgb.astype(np.float64) / 255.0
    )

    identity_records.append({

        "dataset": row.dataset,

        "source_id": row.source_id,

        "condition_normalized":
            str(row.condition_normalized),

        "category": row.category,

        "split": row.split,

        "image_path": row.image_path,

        "local_image_path": row.local_image_path,

        "width": rgb.shape[1],

        "height": rgb.shape[0],

        "native_mode": native_mode,

        "source_match":
            file_source == row.source_id,

        "condition_match":
            file_condition == str(
                row.condition_normalized
            ),

        "category_match":
            file_category == row.category,

        "file_integrity_match":
            local_hash == row.image_sha256,

        "pixel_sha256": pixel_hash,

        **measurements
    })

image_audit_df = pd.DataFrame(identity_records)

assert len(image_audit_df) == 7360

identity_check_columns = [
    "source_match",
    "condition_match",
    "category_match",
    "file_integrity_match"
]

identity_summary_df = pd.DataFrame({

    "check": identity_check_columns,

    "passed": [
        int(image_audit_df[column].sum())
        for column in identity_check_columns
    ],

    "failed": [
        int((~image_audit_df[column]).sum())
        for column in identity_check_columns
    ]
})

print("\nIMAGE IDENTITY VALIDATION")

display(identity_summary_df)

image_audit_df.to_parquet(
    AUDIT_TABLE_DIR / "001_image_content_audit.parquet",
    index=False
)

identity_summary_df.to_csv(
    AUDIT_TABLE_DIR / "002_identity_validation.csv",
    index=False
)

assert image_audit_df[
    identity_check_columns
].all().all(), "Image identity validation failed."


# ------------------------------------------------------------
# 5. EXACT PIXEL DUPLICATE AUDIT
# ------------------------------------------------------------

pixel_duplicate_df = image_audit_df.loc[

    image_audit_df.duplicated(
        "pixel_sha256",
        keep=False
    )

].sort_values("pixel_sha256")

duplicate_summary_df = (

    pixel_duplicate_df.groupby("pixel_sha256")

    .agg(
        images=("source_id", "size"),
        unique_sources=("source_id", "nunique"),
        unique_categories=("category", "nunique"),
        unique_datasets=("dataset", "nunique"),
        unique_splits=("split", "nunique")
    )

    .reset_index()
)

cross_split_duplicates = duplicate_summary_df.loc[
    duplicate_summary_df["unique_splits"] > 1
]

conflicting_label_duplicates = duplicate_summary_df.loc[
    duplicate_summary_df["unique_categories"] > 1
]

pixel_duplicate_df.to_csv(
    AUDIT_TABLE_DIR / "003_pixel_duplicates.csv",
    index=False
)

duplicate_summary_df.to_csv(
    AUDIT_TABLE_DIR / "004_duplicate_summary.csv",
    index=False
)

print("\nPIXEL DUPLICATE AUDIT")

print("Duplicate pixel groups:", len(duplicate_summary_df))

print("Images in duplicate groups:", len(pixel_duplicate_df))

print("Cross-split duplicate groups:", len(cross_split_duplicates))

print("Conflicting-label groups:", len(conflicting_label_duplicates))

if not duplicate_summary_df.empty:
    display(duplicate_summary_df.head(20))


# ------------------------------------------------------------
# 6. CONTRAST CONDITION VALIDATION
# ------------------------------------------------------------

CONTRAST_ORDER = [
    "c100", "c50", "c30", "c15",
    "c10", "c05", "c03", "c01"
]

contrast_audit_df = image_audit_df.loc[
    image_audit_df["dataset"].eq("contrast")
].copy()

assert set(
    contrast_audit_df["condition_normalized"]
) == set(CONTRAST_ORDER)

contrast_summary_df = (

    contrast_audit_df.groupby("condition_normalized")

    .agg(

        images=("source_id", "size"),

        mean_rms_contrast=("rms_contrast", "mean"),

        median_rms_contrast=("rms_contrast", "median"),

        std_rms_contrast=("rms_contrast", "std"),

        min_rms_contrast=("rms_contrast", "min"),

        max_rms_contrast=("rms_contrast", "max"),

        mean_dynamic_range=("robust_dynamic_range", "mean"),

        mean_luminance=("mean_luminance", "mean")
    )

    .reindex(CONTRAST_ORDER)

    .reset_index()
)

contrast_summary_df["nominal_contrast_pct"] = (

    contrast_summary_df["condition_normalized"]

    .str.removeprefix("c")

    .astype(int)
)

contrast_decreasing = bool(

    np.all(

        np.diff(
            contrast_summary_df["mean_rms_contrast"]
        ) <= 0
    )
)

print("\nCONTRAST CONDITION VALIDATION")

display(contrast_summary_df.round(6))

print(
    "Mean measured contrast decreases:",
    contrast_decreasing
)

contrast_summary_df.to_csv(
    AUDIT_TABLE_DIR / "005_contrast_condition_audit.csv",
    index=False
)


# ------------------------------------------------------------
# 7. CONTRAST ACCURACY BY CONDITION
# ------------------------------------------------------------

contrast_accuracy_matrix = (

    human_ai_condition_df.loc[
        human_ai_condition_df["dataset"].eq("contrast")
    ]

    .pivot(
        index="condition_normalized",
        columns="agent",
        values="accuracy_pct"
    )

    .reindex(
        index=CONTRAST_ORDER,
        columns=COMPARISON_ORDER
    )

    .rename(columns=MODEL_DISPLAY_NAMES)
)

assert contrast_accuracy_matrix.notna().all().all()

print("\nCONTRAST ACCURACY BY CONDITION (%)")

display(contrast_accuracy_matrix.round(2))

contrast_accuracy_matrix.to_csv(
    AUDIT_TABLE_DIR / "006_contrast_accuracy_by_condition.csv"
)


# ------------------------------------------------------------
# 8. STRATIFIED TRAIN-ONLY PREPROCESSING SAMPLE
# ------------------------------------------------------------

# Use training images to avoid additional test-driven
# decisions during protocol development.

AUDIT_SAMPLE_PER_CONDITION = 8

sample_parts = []

for _, group in (

    image_audit_df.loc[
        image_audit_df["split"].eq("train")
    ]

    .groupby(
        ["dataset", "condition_normalized"],
        sort=True
    )
):

    sample_parts.append(

        group.sample(
            n=min(AUDIT_SAMPLE_PER_CONDITION, len(group)),
            random_state=42
        )
    )

preprocessing_sample_df = pd.concat(
    sample_parts,
    ignore_index=True
)

assert preprocessing_sample_df["split"].eq("train").all()

assert len(

    preprocessing_sample_df[
        ["dataset", "condition_normalized"]
    ].drop_duplicates()

) == 41

print(
    "\nPreprocessing audit sample:",
    len(preprocessing_sample_df)
)


# ------------------------------------------------------------
# 9. MEASURE MODEL PREPROCESSING EFFECTS
# ------------------------------------------------------------

preprocessing_records = []

for model_name, config in AI_MODEL_CONFIGS.items():

    transform = config["weights"].transforms()

    mean = np.asarray(
        transform.mean,
        dtype=np.float64
    ).reshape(1, 1, 3)

    std = np.asarray(
        transform.std,
        dtype=np.float64
    ).reshape(1, 1, 3)

    for row in tqdm(

        preprocessing_sample_df.itertuples(index=False),

        total=len(preprocessing_sample_df),

        desc=f"Auditing {model_name}"
    ):

        with Image.open(row.local_image_path) as image:

            image = image.convert("RGB")

            # Official preprocessing.

            official_tensor = transform(image)

            # Independently reconstruct spatial preprocessing.

            resized_image = TF.resize(
                image,
                transform.resize_size,
                interpolation=transform.interpolation,
                antialias=transform.antialias
            )

            cropped_image = TF.center_crop(
                resized_image,
                transform.crop_size
            )

            spatial_tensor = TF.pil_to_tensor(
                cropped_image
            ).float() / 255.0

            reconstructed_tensor = TF.normalize(
                spatial_tensor,
                mean=transform.mean,
                std=transform.std
            )

        reconstruction_error = float(

            (
                official_tensor - reconstructed_tensor
            ).abs().max().item()
        )

        # Reverse fixed ImageNet normalization to measure
        # image properties in the original intensity scale.

        normalized_array = (

            official_tensor

            .permute(1, 2, 0)

            .cpu()

            .numpy()

            .astype(np.float64)
        )

        restored_rgb = normalized_array * std + mean

        assert restored_rgb.min() >= -1e-6
        assert restored_rgb.max() <= 1 + 1e-6

        restored_rgb = np.clip(
            restored_rgb,
            0,
            1
        )

        after = audit_image_measurements(
            restored_rgb
        )

        crop_area_retention = (

            cropped_image.width
            * cropped_image.height

        ) / (

            resized_image.width
            * resized_image.height
        )

        preprocessing_records.append({

            "model": model_name,

            "dataset": row.dataset,

            "source_id": row.source_id,

            "condition_normalized":
                row.condition_normalized,

            "category": row.category,

            "split": row.split,

            "original_width": row.width,

            "original_height": row.height,

            "resized_width": resized_image.width,

            "resized_height": resized_image.height,

            "input_width": cropped_image.width,

            "input_height": cropped_image.height,

            "crop_area_retention_pct":
                crop_area_retention * 100,

            "original_rms_contrast":
                row.rms_contrast,

            "processed_rms_contrast":
                after["rms_contrast"],

            "contrast_change":
                after["rms_contrast"]
                - row.rms_contrast,

            "contrast_retention_pct": (

                after["rms_contrast"]
                / row.rms_contrast * 100

                if row.rms_contrast > 1e-8
                else np.nan
            ),

            "original_high_frequency_ratio":
                row.high_frequency_ratio,

            "processed_high_frequency_ratio":
                after["high_frequency_ratio"],

            "high_frequency_change_pp": (

                after["high_frequency_ratio"]
                - row.high_frequency_ratio

            ) * 100,

            "reconstruction_max_error":
                reconstruction_error,

            "reconstruction_passed":
                reconstruction_error <= 1e-6
        })

preprocessing_audit_df = pd.DataFrame(
    preprocessing_records
)

assert len(preprocessing_audit_df) == (
    len(preprocessing_sample_df)
    * len(AI_MODEL_CONFIGS)
)

preprocessing_audit_df.to_parquet(

    AUDIT_TABLE_DIR / "007_preprocessing_audit.parquet",

    index=False
)

assert preprocessing_audit_df[
    "reconstruction_passed"
].all(), "Official preprocessing reconstruction failed."


# ------------------------------------------------------------
# 10. PREPROCESSING SUMMARY
# ------------------------------------------------------------

preprocessing_summary_df = (

    preprocessing_audit_df.groupby(
        ["model", "dataset"]
    )

    .agg(

        images=("source_id", "size"),

        mean_crop_area_retention_pct=(
            "crop_area_retention_pct",
            "mean"
        ),

        mean_original_contrast=(
            "original_rms_contrast",
            "mean"
        ),

        mean_processed_contrast=(
            "processed_rms_contrast",
            "mean"
        ),

        median_contrast_retention_pct=(
            "contrast_retention_pct",
            "median"
        ),

        mean_high_frequency_change_pp=(
            "high_frequency_change_pp",
            "mean"
        ),

        max_reconstruction_error=(
            "reconstruction_max_error",
            "max"
        )
    )

    .reset_index()
)

preprocessing_contrast_df = (

    preprocessing_audit_df.loc[
        preprocessing_audit_df["dataset"].eq("contrast")
    ]

    .groupby(
        ["model", "condition_normalized"]
    )

    .agg(

        images=("source_id", "size"),

        original_rms_contrast=(
            "original_rms_contrast",
            "mean"
        ),

        processed_rms_contrast=(
            "processed_rms_contrast",
            "mean"
        ),

        median_contrast_retention_pct=(
            "contrast_retention_pct",
            "median"
        )
    )

    .reset_index()
)

preprocessing_summary_df.to_csv(

    AUDIT_TABLE_DIR / "008_preprocessing_summary.csv",

    index=False
)

preprocessing_contrast_df.to_csv(

    AUDIT_TABLE_DIR / "009_preprocessing_contrast_summary.csv",

    index=False
)

print("\nPREPROCESSING EFFECTS BY MODEL AND DATASET")

display(preprocessing_summary_df.round(5))

print("\nCONTRAST RETENTION BY CONDITION")

display(

    preprocessing_contrast_df.pivot(

        index="condition_normalized",

        columns="model",

        values="median_contrast_retention_pct"

    ).reindex(CONTRAST_ORDER).round(2)
)


# ------------------------------------------------------------
# 11. VISUALIZATION SAVE FUNCTION
# ------------------------------------------------------------

def save_audit_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "svg"]:

        fig.savefig(

            AUDIT_FIGURE_DIR / f"{name}.{extension}",

            dpi=300,

            bbox_inches="tight",

            facecolor="white"
        )

    plt.show()
    plt.close(fig)


# ------------------------------------------------------------
# 12. ACTUAL CONTRAST DISTRIBUTION
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

sns.boxplot(

    data=contrast_audit_df,

    x="condition_normalized",

    y="rms_contrast",

    order=CONTRAST_ORDER,

    color="#0072B2",

    ax=ax
)

ax.set_title(
    "Measured Image Contrast by Experimental Condition"
)

ax.set_xlabel("Nominal Contrast Condition")
ax.set_ylabel("RMS Luminance Contrast")
ax.grid(axis="y", alpha=0.2)

save_audit_figure(
    fig,
    "001_measured_contrast_distribution"
)


# ------------------------------------------------------------
# 13. CONTRAST ACCURACY HEATMAP
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

sns.heatmap(

    contrast_accuracy_matrix,

    annot=True,

    fmt=".2f",

    cmap="YlGnBu",

    vmin=0,

    vmax=100,

    linewidths=0.5,

    cbar_kws={"label": "Accuracy (%)"},

    ax=ax
)

ax.set_title(
    "Human and AI Accuracy Across Contrast Conditions"
)

ax.set_xlabel("Decision Maker")
ax.set_ylabel("Contrast Condition")

save_audit_figure(
    fig,
    "002_contrast_accuracy_heatmap"
)


# ------------------------------------------------------------
# 14. CONTRAST BEFORE AND AFTER PREPROCESSING
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 6))

sample_original_contrast = (

    preprocessing_audit_df.loc[

        preprocessing_audit_df["dataset"].eq("contrast")

    ]

    .drop_duplicates(IP_KEYS)

    .groupby("condition_normalized")[
        "original_rms_contrast"
    ]

    .mean()

    .reindex(CONTRAST_ORDER)
)

ax.plot(

    range(len(CONTRAST_ORDER)),

    sample_original_contrast,

    color="black",

    linestyle="--",

    marker="o",

    linewidth=3,

    label="Original images"
)

for model_name in AI_MODEL_CONFIGS:

    group = (

        preprocessing_contrast_df.loc[

            preprocessing_contrast_df["model"].eq(model_name)

        ]

        .set_index("condition_normalized")

        .reindex(CONTRAST_ORDER)
    )

    ax.plot(

        range(len(CONTRAST_ORDER)),

        group["processed_rms_contrast"],

        marker="o",

        color=COMPARISON_PALETTE[model_name],

        label=MODEL_DISPLAY_NAMES[model_name]
    )

ax.set_xticks(range(len(CONTRAST_ORDER)))
ax.set_xticklabels(CONTRAST_ORDER)

ax.set_title(
    "Contrast Before and After Official Model Preprocessing"
)

ax.set_xlabel("Contrast Condition")
ax.set_ylabel("Mean RMS Contrast")
ax.legend()
ax.grid(alpha=0.2)

save_audit_figure(
    fig,
    "003_preprocessing_contrast_comparison"
)


# ------------------------------------------------------------
# 15. PREPROCESSING FREQUENCY EFFECTS
# ------------------------------------------------------------

frequency_change_matrix = (

    preprocessing_summary_df.pivot(

        index="dataset",

        columns="model",

        values="mean_high_frequency_change_pp"
    )

    .reindex(

        index=COMPARISON_DATASET_ORDER,

        columns=COMPARISON_ORDER[1:]
    )

    .rename(columns=MODEL_DISPLAY_NAMES)
)

finite_frequency_values = (

    frequency_change_matrix.to_numpy(dtype=float)

)

finite_frequency_values = finite_frequency_values[
    np.isfinite(finite_frequency_values)
]

assert finite_frequency_values.size > 0

frequency_limit = max(

    1.0,

    float(
        np.abs(finite_frequency_values).max()
    )
)

fig, ax = plt.subplots(figsize=(12, 6))

sns.heatmap(

    frequency_change_matrix,

    annot=True,

    fmt="+.2f",

    cmap="RdBu",

    center=0,

    vmin=-frequency_limit,

    vmax=frequency_limit,

    linewidths=0.5,

    cbar_kws={
        "label": "High-frequency energy change (pp)"
    },

    ax=ax
)

ax.set_title(
    "Frequency Distribution Changes After Preprocessing"
)

ax.set_xlabel("Model")
ax.set_ylabel("Distortion Type")

save_audit_figure(
    fig,
    "004_preprocessing_frequency_effects"
)


# ------------------------------------------------------------
# 16. FINAL AUDIT STATUS
# ------------------------------------------------------------

audit_flags = {

    "image_identity":
        bool(
            image_audit_df[
                identity_check_columns
            ].all().all()
        ),

    "no_cross_split_pixel_duplicates":
        cross_split_duplicates.empty,

    "no_conflicting_duplicate_labels":
        conflicting_label_duplicates.empty,

    "contrast_condition_order":
        contrast_decreasing,

    "preprocessing_reconstruction":
        bool(
            preprocessing_audit_df[
                "reconstruction_passed"
            ].all()
        )
}

audit_status_df = pd.DataFrame([

    {
        "check": name,
        "status": "PASSED" if passed else "REVIEW"
    }

    for name, passed in audit_flags.items()
])

audit_status_df.to_csv(

    AUDIT_TABLE_DIR / "010_audit_status.csv",

    index=False
)

print("\n" + "=" * 65)

print("EXPERIMENTAL VALIDITY AUDIT SUMMARY")

print("=" * 65)

display(audit_status_df)

print("Audited images:", len(image_audit_df))

print("Identity checks:", len(image_audit_df) * 4)

print("Duplicate pixel groups:", len(duplicate_summary_df))

print("Cross-split duplicate groups:", len(cross_split_duplicates))

print("Conflicting-label groups:", len(conflicting_label_duplicates))

print("Contrast images:", len(contrast_audit_df))

print("Preprocessing sample images:", len(preprocessing_sample_df))

print("Preprocessing comparisons:", len(preprocessing_audit_df))

print(
    "Preprocessing reconstruction tests passed:",
    int(
        preprocessing_audit_df[
            "reconstruction_passed"
        ].sum()
    )
)

print("Human stimulus pixel equivalence: NOT VERIFIED")

print("Additional model inference: 0")

print("Existing model predictions modified: 0")

print("Existing image features modified: 0")

print("Saved figures: 4")

print(
    "Elapsed seconds:",
    round(time.perf_counter() - audit_start, 2)
)

if all(audit_flags.values()):

    print("\nAUTOMATED CHECKS PASSED — SCIENTIFIC REVIEW REQUIRED")

else:

    print("\nAUDIT FLAGS REQUIRE INVESTIGATION")
