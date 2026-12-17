# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 260
AUDIT_DIR = PROJECT_DIR / "data" / "methodological_audit_v2"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

audit = spectral_benchmark_df.copy()
feature_keys = sorted(ALL_IMAGE_FEATURE_KEYS)

# Veri bütünlüğü kontrolü
assert len(feature_keys) == 407
assert len(audit) == 7360
assert not audit.duplicated(IP_KEYS).any()
assert audit["human_trials"].sum() == 29440
assert audit["correct_responses"].sum() == 17069

# Metinsel metadata alanlarını ayır
metadata_features = {
    "resolution",
    "native_mode",
    "native_dtype"
}

numeric_feature_keys = [
    f for f in feature_keys
    if f not in metadata_features
]

# Yalnızca sayısal özellikleri dönüştür
numeric_raw = audit[numeric_feature_keys].apply(
    pd.to_numeric, errors="coerce"
)

X = numeric_raw.replace([np.inf, -np.inf], np.nan)

# Özellik kalite tablosu
quality = pd.DataFrame({"feature": feature_keys})

quality["family"] = quality["feature"].map(
    combined_feature_type
)

quality["is_metadata"] = quality["feature"].isin(
    metadata_features
)

# Gerçek eksik değerler
quality["missing_count"] = quality["feature"].map(
    audit[feature_keys].isna().sum()
)

# Hatalı sayısal dönüşümler
invalid_numeric = (
    audit[numeric_feature_keys].notna()
    & numeric_raw.isna()
).sum()

quality["invalid_numeric_count"] = (
    quality["feature"].map(invalid_numeric)
    .fillna(0).astype(int)
)

# Sonsuz değerler
quality["infinite_count"] = (
    quality["feature"].map(np.isinf(numeric_raw).sum())
    .fillna(0).astype(int)
)

quality["missing_or_nonfinite"] = (
    quality["missing_count"]
    + quality["invalid_numeric_count"]
    + quality["infinite_count"]
)

# Benzersiz değer sayıları
unique_counts = pd.concat([
    X.nunique(),
    audit[
        [f for f in feature_keys if f in metadata_features]
    ].nunique()
])

quality["unique_values"] = quality["feature"].map(
    unique_counts
)

# Doğrulama amaçlı ve dairesel özellikler
quality["validation_only"] = (
    quality["feature"].str.contains("parseval")
    | quality["feature"].isin(["spectral_spatial_energy"])
)

quality["circular"] = quality["feature"].eq(
    "spectral_dominant_orientation_deg"
)

# Standart betimsel analiz için uygun özellikler
quality["eligible_descriptive"] = (
    ~quality["is_metadata"]
    & ~quality["validation_only"]
    & ~quality["circular"]
    & quality["unique_values"].gt(1)
    & quality["missing_or_nonfinite"].eq(0)
)

# Kalite özeti
print("FEATURE QUALITY SUMMARY")

display(
    quality.groupby("family").agg(
        features=("feature", "size"),
        metadata=("is_metadata", "sum"),
        eligible=("eligible_descriptive", "sum"),
        missing=("missing_count", "sum"),
        invalid_numeric=("invalid_numeric_count", "sum"),
        infinite=("infinite_count", "sum")
    )
)

print("\nMETADATA FEATURES")

display(
    quality.loc[
        quality["is_metadata"],
        ["feature", "family", "unique_values", "missing_count"]
    ]
)

print("\nACTUAL DATA QUALITY PROBLEMS")

display(
    quality.loc[
        quality["missing_or_nonfinite"].gt(0)
    ]
)

# Yüksek korelasyonlu özellik çiftleri
eligible = quality.loc[
    quality["eligible_descriptive"], "feature"
].tolist()

corr = X[eligible].corr(
    method="spearman",
    min_periods=30
)

a, b = np.where(
    np.triu(corr.abs().to_numpy() >= 0.95, k=1)
)

redundancy = pd.DataFrame({
    "feature_a": corr.index[a],
    "feature_b": corr.columns[b],
    "rho": corr.to_numpy()[a, b]
})

# Sonuçları kaydet
quality.to_csv(
    AUDIT_DIR / "feature_quality.csv",
    index=False
)

redundancy.to_csv(
    AUDIT_DIR / "redundancy_pairs.csv",
    index=False
)

# Genel sonuç
print("\n" + "=" * 60)
print("FINAL FEATURE QUALITY SUMMARY")
print("=" * 60)

print("Total features:", len(feature_keys))
print("Metadata features:", quality["is_metadata"].sum())
print("Numeric features:", len(numeric_feature_keys))
print("Actual missing values:", quality["missing_count"].sum())
print("Invalid numeric values:", quality["invalid_numeric_count"].sum())
print("Infinite values:", quality["infinite_count"].sum())
print("Eligible descriptive features:", len(eligible))
print("Highly correlated pairs:", len(redundancy))
print("Original features preserved: True")
print("Image reprocessing: False")

# %% Original notebook cell 262
source_audit = audit.groupby("dataset").agg(images=("source_id","size"),unique_sources=("source_id","nunique")).reset_index()
source_audit["repeated_rows"] = source_audit.images - source_audit.unique_sources
cross_source = audit.groupby("source_id").dataset.nunique()
print("Sources appearing in multiple datasets:", int((cross_source > 1).sum()))
trials = human_trials_df.copy()
participant_audit = trials.groupby(["dataset","subj"],dropna=False).agg(trials=("is_correct","size"),accuracy=("is_correct","mean"),sources=("source_id","nunique")).reset_index()
source_audit.to_csv(AUDIT_DIR / "source_audit.csv",index=False)
participant_audit.to_csv(AUDIT_DIR / "participant_audit.csv",index=False)
display(source_audit)
display(participant_audit.groupby("dataset").agg(participants=("subj","size"),min_trials=("trials","min"),max_trials=("trials","max")))

# %% Original notebook cell 264
from scipy.stats import spearmanr

MIN_CORRELATION_N = 30


def safe_controlled_spearman(x, y):

    valid = np.isfinite(x) & np.isfinite(y)

    x = np.asarray(x)[valid]
    y = np.asarray(y)[valid]

    n = len(x)

    if n < MIN_CORRELATION_N:
        return np.nan, n, "Insufficient observations"

    if np.unique(x).size < 2:
        return np.nan, n, "Constant feature"

    if np.unique(y).size < 2:
        return np.nan, n, "Constant target"

    rho = spearmanr(x, y).statistic

    if not np.isfinite(rho):
        return np.nan, n, "Undefined correlation"

    return float(rho), n, "Valid"


controlled_records = []

for dataset, sub in audit.groupby(
    "dataset", observed=True
):

    cols = eligible + ["human_accuracy"]

    values = sub[cols].apply(
        pd.to_numeric, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    # Deney koşulu ve kategori bazında merkezleme
    groups = [
        sub["condition_normalized"],
        sub["category"]
    ]

    centered = values - values.groupby(
        groups, observed=True
    ).transform("mean")

    raw_target = values["human_accuracy"].to_numpy()
    centered_target = centered["human_accuracy"].to_numpy()

    for feature in eligible:

        raw_rho, raw_n, raw_status = (
            safe_controlled_spearman(
                values[feature].to_numpy(),
                raw_target
            )
        )

        centered_rho, centered_n, centered_status = (
            safe_controlled_spearman(
                centered[feature].to_numpy(),
                centered_target
            )
        )

        controlled_records.append({
            "dataset": dataset,
            "feature": feature,
            "family": combined_feature_type(feature),
            "raw_rho": raw_rho,
            "centered_rho": centered_rho,
            "raw_n": raw_n,
            "n": centered_n,
            "raw_status": raw_status,
            "centered_status": centered_status
        })

controlled = pd.DataFrame(controlled_records)

controlled["abs_raw"] = controlled["raw_rho"].abs()

controlled["abs_centered"] = (
    controlled["centered_rho"].abs()
)

# Veri bütünlüğü kontrolü
expected_rows = audit["dataset"].nunique() * len(eligible)

assert len(controlled) == expected_rows

assert not controlled.duplicated(
    ["dataset", "feature"]
).any()

# Korelasyon sınırlarını doğrula
for col in ["raw_rho", "centered_rho"]:

    valid_rho = controlled[col].dropna()

    assert valid_rho.abs().le(1 + 1e-12).all()

# Karşılaştırmada iki korelasyonu da geçerli olan
# aynı özellik kümesini kullan
paired = controlled.loc[
    controlled["raw_status"].eq("Valid")
    & controlled["centered_status"].eq("Valid")
].copy()

controlled_summary = paired.groupby(
    ["dataset", "family"]
).agg(
    valid_features=("feature", "size"),
    abs_raw=("abs_raw", "median"),
    abs_centered=("abs_centered", "median")
)

# Sonuçları kaydet
controlled.to_csv(
    AUDIT_DIR / "controlled_all_features.csv",
    index=False
)

controlled_summary.to_csv(
    AUDIT_DIR / "controlled_summary.csv"
)

print("CONTROLLED CORRELATION SUMMARY")

display(controlled_summary)

print("\nRAW CORRELATION STATUS")

display(controlled["raw_status"].value_counts())

print("\nCENTERED CORRELATION STATUS")

display(controlled["centered_status"].value_counts())

print("\nUNDEFINED CORRELATIONS")

display(
    controlled.loc[
        controlled["raw_status"].ne("Valid")
        | controlled["centered_status"].ne("Valid"),
        [
            "dataset",
            "feature",
            "raw_status",
            "centered_status",
            "n"
        ]
    ]
)

print("\nTotal comparisons:", len(controlled))
print("Valid paired comparisons:", len(paired))
print("Expected comparisons:", expected_rows)
print("Controlled correlation audit: COMPLETED")

# %% Original notebook cell 266
rng_audit = np.random.default_rng(42)
ci_records = []
for dataset, sub in trials.groupby("dataset",observed=True):
    if sub.subj.isna().any():
        raise ValueError(f"Missing participant IDs: {dataset}")
    agg = sub.groupby("subj").is_correct.agg(["sum","count"]).to_numpy(dtype=float)
    k = len(agg)
    if k < 2:
        lo = hi = np.nan
    else:
        samples = agg[rng_audit.integers(0,k,size=(2000,k))].sum(axis=1)
        lo,hi = np.quantile(samples[:,0]/samples[:,1],[.025,.975])
    ci_records.append({"dataset":dataset,"participants":k,"accuracy":sub.is_correct.mean(),"ci_low":lo,"ci_high":hi})
participant_ci = pd.DataFrame(ci_records)
participant_ci.to_csv(AUDIT_DIR / "participant_bootstrap_ci.csv",index=False)
display(participant_ci)
print("Audit outputs:", AUDIT_DIR)

# %% Original notebook cell 268
# ============================================================
# FINAL BULK CHECKPOINT VERIFICATION
# ============================================================

checkpoint_start = time.perf_counter()

checkpoint_configs = [
    (
        pixel_features_df,
        PIXEL_STAGE,
        extract_pixel_features,
        pixel_worker,
        {},
        EXPECTED_PIXEL_KEYS
    ),
    (
        spatial_features_df,
        SPATIAL_STAGE,
        extract_spatial_features,
        spatial_worker,
        SPATIAL_PARAMETERS,
        EXPECTED_SPATIAL_KEYS
    ),
    (
        spectral_features_df,
        SPECTRAL_STAGE,
        extract_spectral_features,
        spectral_worker,
        SPECTRAL_PARAMETERS,
        EXPECTED_SPECTRAL_KEYS
    )
]

checkpoint_records = []

cache_stats_before = CACHE_STATS.copy()

for (
    original,
    stage,
    extractor,
    worker,
    parameters,
    expected_keys
) in checkpoint_configs:

    load_start = time.perf_counter()

    restored = load_bulk_checkpoint(
        benchmark=ip_benchmark_df,
        stage=stage,
        extractor=extractor,
        worker=worker,
        parameters=parameters,
        expected_keys=expected_keys
    )

    assert restored is not None, (
        f"Invalid checkpoint: {stage}"
    )

    original = original.copy()

    original["image_path"] = (
        original["image_path"].map(str)
    )

    pd.testing.assert_frame_equal(
        original.reset_index(drop=True),
        restored.reset_index(drop=True),
        check_dtype=True,
        check_exact=True
    )

    checkpoint_records.append({
        "stage": stage,
        "images": len(restored),
        "features": len(expected_keys),
        "load_seconds": round(
            time.perf_counter() - load_start,
            3
        ),
        "validation": "PASSED"
    })

checkpoint_summary_df = pd.DataFrame(
    checkpoint_records
)

assert len(checkpoint_summary_df) == 3

assert checkpoint_summary_df[
    "images"
].eq(7360).all()

assert checkpoint_summary_df[
    "features"
].sum() == 407

assert CACHE_STATS == cache_stats_before

checkpoint_summary_df.to_csv(
    CHECKPOINT_DIR / "checkpoint_final_verification.csv",
    index=False
)

display(checkpoint_summary_df)

print("\nBULK CHECKPOINT VERIFICATION: PASSED")
print("Images reprocessed: 0")
print("Total features preserved: 407")

print(
    "Elapsed seconds:",
    round(
        time.perf_counter() - checkpoint_start,
        2
    )
)

# %% Original notebook cell 270
# ============================================================
# SYNTHETIC PIXEL AND SPATIAL FEATURE VALIDATION
# ============================================================

synthetic_start = time.perf_counter()

SYNTHETIC_SIZE = 128

synthetic_results = []


# ------------------------------------------------------------
# 1. CONTROLLED SYNTHETIC IMAGES
# ------------------------------------------------------------

size = SYNTHETIC_SIZE

black_image = np.zeros(
    (size, size), dtype=np.uint8
)

white_image = np.full(
    (size, size), 255, dtype=np.uint8
)

gray_image = np.full(
    (size, size), 128, dtype=np.uint8
)

vertical_edge = black_image.copy()
vertical_edge[:, size // 2:] = 255

horizontal_edge = black_image.copy()
horizontal_edge[size // 2:, :] = 255

checkerboard = (
    (
        np.indices((size, size))[0] // 8
        + np.indices((size, size))[1] // 8
    ) % 2 * 255
).astype(np.uint8)

red_image = np.zeros(
    (size, size, 3), dtype=np.uint8
)

red_image[:, :, 0] = 255

synthetic_images = {
    "black": (black_image, "L"),
    "white": (white_image, "L"),
    "gray": (gray_image, "L"),
    "vertical_edge": (vertical_edge, "L"),
    "horizontal_edge": (horizontal_edge, "L"),
    "checkerboard": (checkerboard, "L"),
    "red": (red_image, "RGB")
}

print("Synthetic images:", len(synthetic_images))


# ------------------------------------------------------------
# 2. FEATURE EXTRACTION WITHOUT CACHE
# ------------------------------------------------------------

synthetic_pixel = {}
synthetic_spatial = {}

for name, (native, mode) in synthetic_images.items():

    rgb, gray = image_color_spaces(
        native, mode
    )

    pixel = extract_pixel_features(
        native, mode, rgb, gray
    )

    spatial = extract_spatial_features(
        native, mode, rgb, gray,
        **SPATIAL_PARAMETERS
    )

    synthetic_pixel[name] = pixel
    synthetic_spatial[name] = spatial

print("Synthetic feature extraction completed.")


# ------------------------------------------------------------
# 3. VALIDATION HELPERS
# ------------------------------------------------------------

def synthetic_check(
    family,
    image,
    test,
    passed,
    observed,
    expected
):

    synthetic_results.append({
        "family": family,
        "image": image,
        "test": test,
        "observed": str(observed),
        "expected": str(expected),
        "status": "PASSED" if passed else "FAILED"
    })


def synthetic_close(
    family,
    image,
    feature,
    observed,
    expected,
    atol=1e-6
):

    passed = (
        observed is not None
        and np.isfinite(observed)
        and np.isclose(
            observed,
            expected,
            atol=atol,
            rtol=1e-6
        )
    )

    synthetic_check(
        family,
        image,
        feature,
        passed,
        observed,
        expected
    )


# ------------------------------------------------------------
# 4. FEATURE SCHEMA VALIDATION
# ------------------------------------------------------------

for name in synthetic_images:

    for family, features, expected_keys in [
        (
            "Pixel",
            synthetic_pixel[name],
            EXPECTED_PIXEL_KEYS
        ),
        (
            "Spatial",
            synthetic_spatial[name],
            EXPECTED_SPATIAL_KEYS
        )
    ]:

        synthetic_check(
            family,
            name,
            "feature_schema",
            set(features) == set(expected_keys),
            len(features),
            len(expected_keys)
        )

        invalid_values = [
            key
            for key, value in features.items()
            if isinstance(value, (float, np.floating))
            and not np.isfinite(value)
        ]

        synthetic_check(
            family,
            name,
            "finite_numeric_values",
            len(invalid_values) == 0,
            invalid_values,
            []
        )


# ------------------------------------------------------------
# 5. PIXEL FEATURE VALIDATION
# ------------------------------------------------------------

for name, expected_mean in [
    ("black", 0.0),
    ("white", 1.0),
    ("gray", 128 / 255),
    ("vertical_edge", 0.5),
    ("horizontal_edge", 0.5),
    ("checkerboard", 0.5),
    ("red", 0.299)
]:

    features = synthetic_pixel[name]

    synthetic_close(
        "Pixel", name,
        "gray_mean",
        features["gray_mean"],
        expected_mean
    )

    synthetic_close(
        "Pixel", name,
        "pixel_count",
        features["pixel_count"],
        size * size
    )

    synthetic_close(
        "Pixel", name,
        "aspect_ratio",
        features["aspect_ratio"],
        1.0
    )


# Constant grayscale images

for name in ["black", "white", "gray"]:

    features = synthetic_pixel[name]

    synthetic_close(
        "Pixel", name,
        "gray_std",
        features["gray_std"],
        0.0
    )

    synthetic_check(
        "Pixel", name,
        "constant_image",
        bool(features["is_constant_image"]),
        features["is_constant_image"],
        True
    )

    synthetic_check(
        "Pixel", name,
        "achromatic_image",
        bool(features["is_achromatic"]),
        features["is_achromatic"],
        True
    )

    synthetic_check(
        "Pixel", name,
        "undefined_channel_correlation",
        features["red_green_correlation"] is None,
        features["red_green_correlation"],
        None
    )


# Binary intensity distributions

for name in [
    "vertical_edge",
    "horizontal_edge",
    "checkerboard"
]:

    features = synthetic_pixel[name]

    synthetic_close(
        "Pixel", name,
        "gray_std",
        features["gray_std"],
        0.5
    )

    synthetic_close(
        "Pixel", name,
        "red_green_correlation",
        features["red_green_correlation"],
        1.0
    )

    synthetic_close(
        "Pixel", name,
        "rgb_black_ratio",
        features["rgb_black_ratio"],
        0.5
    )

    synthetic_close(
        "Pixel", name,
        "rgb_white_ratio",
        features["rgb_white_ratio"],
        0.5
    )


# Pure red image

red_features = synthetic_pixel["red"]

for feature, expected in {
    "red_mean": 1.0,
    "green_mean": 0.0,
    "blue_mean": 0.0,
    "saturation_mean": 1.0,
    "value_mean": 1.0,
    "red_green_mae": 1.0,
    "red_blue_mae": 1.0,
    "green_blue_mae": 0.0
}.items():

    synthetic_close(
        "Pixel", "red",
        feature,
        red_features[feature],
        expected
    )

synthetic_check(
    "Pixel", "red",
    "non_achromatic_image",
    not red_features["is_achromatic"],
    red_features["is_achromatic"],
    False
)


# ------------------------------------------------------------
# 6. SPATIAL FEATURE VALIDATION
# ------------------------------------------------------------

# Constant intensity images

for name in ["black", "white", "gray"]:

    features = synthetic_spatial[name]

    expected_values = {
        "shannon_entropy": 0.0,
        "normalized_entropy": 0.0,
        "intensity_uniformity": 1.0,
        "occupied_intensity_levels": 1,
        "gradient_energy": 0.0,
        "canny_edge_count": 0,
        "canny_edge_density": 0.0,
        "laplacian_variance": 0.0,
        "tenengrad": 0.0,
        "brenner_combined": 0.0,
        "glcm_contrast_mean": 0.0,
        "glcm_homogeneity_mean": 1.0,
        "structure_tensor_energy": 0.0
    }

    for feature, expected in expected_values.items():

        synthetic_close(
            "Spatial", name,
            feature,
            features[feature],
            expected
        )

    synthetic_check(
        "Spatial", name,
        "undefined_gradient_orientation",
        features[
            "gradient_orientation_entropy"
        ] is None,
        features[
            "gradient_orientation_entropy"
        ],
        None
    )


# Binary intensity entropy

for name in [
    "vertical_edge",
    "horizontal_edge",
    "checkerboard"
]:

    features = synthetic_spatial[name]

    for feature, expected in {
        "shannon_entropy": 1.0,
        "normalized_entropy": 0.125,
        "intensity_uniformity": 0.5,
        "occupied_intensity_levels": 2
    }.items():

        synthetic_close(
            "Spatial", name,
            feature,
            features[feature],
            expected
        )

    synthetic_check(
        "Spatial", name,
        "positive_edge_density",
        features["canny_edge_density"] > 0,
        features["canny_edge_density"],
        "> 0"
    )


# ------------------------------------------------------------
# 7. DIRECTIONAL GRADIENT VALIDATION
# ------------------------------------------------------------

vertical = synthetic_spatial["vertical_edge"]
horizontal = synthetic_spatial["horizontal_edge"]

synthetic_check(
    "Spatial",
    "vertical_edge",
    "horizontal_gradient_dominance",
    vertical["horizontal_gradient_energy"]
    > vertical["vertical_gradient_energy"],
    vertical["horizontal_gradient_energy"],
    "> vertical gradient energy"
)

synthetic_close(
    "Spatial",
    "vertical_edge",
    "vertical_gradient_energy",
    vertical["vertical_gradient_energy"],
    0.0
)

synthetic_check(
    "Spatial",
    "horizontal_edge",
    "vertical_gradient_dominance",
    horizontal["vertical_gradient_energy"]
    > horizontal["horizontal_gradient_energy"],
    horizontal["vertical_gradient_energy"],
    "> horizontal gradient energy"
)

synthetic_close(
    "Spatial",
    "horizontal_edge",
    "horizontal_gradient_energy",
    horizontal["horizontal_gradient_energy"],
    0.0
)

synthetic_close(
    "Spatial",
    "rotation_consistency",
    "gradient_energy",
    vertical["gradient_energy"],
    horizontal["gradient_energy"]
)

synthetic_close(
    "Spatial",
    "rotation_consistency",
    "canny_edge_density",
    vertical["canny_edge_density"],
    horizontal["canny_edge_density"]
)


# ------------------------------------------------------------
# 8. TEXTURE AND SHARPNESS VALIDATION
# ------------------------------------------------------------

checker = synthetic_spatial["checkerboard"]

for feature in [
    "gradient_energy",
    "canny_edge_density",
    "laplacian_variance",
    "glcm_contrast_mean",
    "tenengrad"
]:

    synthetic_check(
        "Spatial",
        "checkerboard",
        f"increased_{feature}",
        checker[feature] > vertical[feature],
        checker[feature],
        f"> {vertical[feature]}"
    )


# ------------------------------------------------------------
# 9. INTERNAL MATHEMATICAL CONSISTENCY
# ------------------------------------------------------------

for name, features in synthetic_spatial.items():

    synthetic_close(
        "Spatial", name,
        "gradient_energy_consistency",
        features["gradient_energy"],
        features["horizontal_gradient_energy"]
        + features["vertical_gradient_energy"]
    )

    synthetic_close(
        "Spatial", name,
        "tenengrad_consistency",
        features["tenengrad"],
        features["gradient_energy"]
    )

    synthetic_close(
        "Spatial", name,
        "edge_density_consistency",
        features["canny_edge_density"],
        features["canny_edge_count"] / (size * size)
    )

    lbp_keys = [
        key for key in features
        if key.startswith("lbp_bin_")
    ]

    synthetic_close(
        "Spatial", name,
        "lbp_probability_sum",
        sum(features[key] for key in lbp_keys),
        1.0
    )

    synthetic_close(
        "Spatial", name,
        "lbp_ratio_consistency",
        features["lbp_uniform_ratio"]
        + features["lbp_nonuniform_ratio"],
        1.0
    )


# ------------------------------------------------------------
# 10. VALIDATION REPORT
# ------------------------------------------------------------

synthetic_validation_df = pd.DataFrame(
    synthetic_results
)

synthetic_summary_df = (
    synthetic_validation_df
    .groupby(["family", "status"])
    .size()
    .unstack(fill_value=0)
)

failed_synthetic_df = synthetic_validation_df[
    synthetic_validation_df["status"] == "FAILED"
].copy()

synthetic_output_dir = (
    PROJECT_DIR / "data" / "synthetic_validation"
)

synthetic_output_dir.mkdir(
    parents=True,
    exist_ok=True
)

synthetic_validation_df.to_csv(
    synthetic_output_dir
    / "pixel_spatial_validation.csv",
    index=False
)

synthetic_summary_df.to_csv(
    synthetic_output_dir
    / "pixel_spatial_validation_summary.csv"
)

print("\n" + "=" * 65)
print("SYNTHETIC FEATURE VALIDATION RESULTS")
print("=" * 65)

display(synthetic_summary_df)

print("Synthetic images:", len(synthetic_images))
print("Total tests:", len(synthetic_validation_df))

print(
    "Passed:",
    synthetic_validation_df["status"]
    .eq("PASSED").sum()
)

print("Failed:", len(failed_synthetic_df))

print(
    "Elapsed seconds:",
    round(
        time.perf_counter() - synthetic_start,
        3
    )
)

if not failed_synthetic_df.empty:

    print("\nFAILED VALIDATION TESTS")

    display(failed_synthetic_df)

    raise AssertionError(
        "Synthetic feature validation failed."
    )

print("\nPIXEL AND SPATIAL VALIDATION: PASSED")
