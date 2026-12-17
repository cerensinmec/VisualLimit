# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 239
# Ortak BH düzeltmesi: geçersiz p değerlerini dışarıda bırakır.
import numpy as np

def spectral_bh_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan)
    valid = np.isfinite(p) & (p >= 0) & (p <= 1)
    if valid.any():
        v = p[valid]
        order = np.argsort(v)
        ranked = v[order] * len(v) / np.arange(1, len(v)+1)
        restored = np.empty_like(v)
        restored[order] = np.clip(np.minimum.accumulate(ranked[::-1])[::-1], 0, 1)
        q[valid] = restored
    return q

assert np.allclose(spectral_bh_adjust([.01,.04,.03,np.nan])[:3], [.03,.04,.04])

# %% Original notebook cell 240

# ============================================================
# 50 — SPECTRAL FEATURE STATISTICAL ANALYSIS
# VisualLimit
# ============================================================

import json
import time
import warnings
import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu
from IPython.display import display
from tqdm.auto import tqdm

start = time.perf_counter()


# ============================================================
# 1. READINESS VALIDATION
# ============================================================

assert spectral_readiness["spectral_extraction_ready"]
assert spectral_readiness["parseval_validation_passed"]

assert len(spectral_benchmark_df) == 7360
assert len(EXPECTED_SPECTRAL_KEYS) == 162
assert len(ALL_IMAGE_FEATURE_KEYS) == 407

assert not spectral_benchmark_df.duplicated(IP_KEYS).any()

assert spectral_benchmark_df["human_trials"].sum() == 29440
assert spectral_benchmark_df["correct_responses"].sum() == 17069

assert ALL_IMAGE_FEATURE_KEYS.issubset(
    spectral_benchmark_df.columns
)

spectral_analysis_df = spectral_benchmark_df.copy()

SPECTRAL_NUMERIC_FEATURES = sorted(
    EXPECTED_SPECTRAL_KEYS
)

spectral_statistics_tables = []


def save_spectral_analysis_table(frame, filename):

    path = SPECTRAL_TABLES_DIR / filename

    save_pixel_table(frame, path)

    spectral_statistics_tables.append(filename)

    return path


print("=" * 70)
print("SPECTRAL FEATURE STATISTICAL ANALYSIS")
print("=" * 70)

print("Images:", len(spectral_analysis_df))
print("Spectral features:", len(SPECTRAL_NUMERIC_FEATURES))
print("Combined features:", len(ALL_IMAGE_FEATURE_KEYS))


# ============================================================
# 2. SPECTRAL FEATURE FAMILY CLASSIFICATION
# ============================================================

def spectral_feature_family(feature):

    if (
        "parseval" in feature
        or feature == "spectral_spatial_energy"
    ):
        return "Energy Validation"

    if feature.startswith("spectral_radial"):
        return "Radial Power Spectrum"

    if feature.startswith("spectral_orientation"):
        return "Orientation Energy"

    if feature == "spectral_dominant_orientation_deg":
        return "Orientation Energy"

    if feature.startswith("spectral_phase"):
        return "Fourier Phase"

    if feature.startswith("spectral_rolloff"):
        return "Spectral Roll-off"

    if feature.startswith("spectral_slope"):
        return "Spectral Slope"

    if (
        "_band_" in feature
        or feature in [
            "spectral_high_low_ratio",
            "spectral_mid_low_ratio",
            "spectral_high_mid_ratio"
        ]
    ):
        return "Frequency Bands"

    if feature.startswith("spectral_amplitude"):
        return "Amplitude Statistics"

    if feature in [
        "spectral_centroid",
        "spectral_bandwidth",
        "spectral_skewness",
        "spectral_kurtosis"
    ]:
        return "Spectral Moments"

    if feature in [
        "spectral_entropy",
        "spectral_entropy_normalized",
        "spectral_energy_concentration",
        "spectral_flatness",
        "spectral_crest"
    ]:
        return "Spectral Information"

    if (
        feature.startswith("spectral_power")
        or feature.startswith("spectral_log_power")
    ):
        return "Power Statistics"

    if feature in [
        "spectral_total_power",
        "spectral_dc_power",
        "spectral_ac_power",
        "spectral_mean_power",
        "spectral_dc_ratio",
        "spectral_ac_ratio"
    ]:
        return "Spectral Energy"

    return "Other"


spectral_family_df = pd.DataFrame([
    {
        "feature": feature,
        "family": spectral_feature_family(feature)
    }
    for feature in SPECTRAL_NUMERIC_FEATURES
])

assert len(spectral_family_df) == 162

assert not spectral_family_df[
    "family"
].eq("Other").any()

save_spectral_analysis_table(
    spectral_family_df,
    "006_spectral_feature_families.csv"
)

print("\nSPECTRAL FEATURE FAMILIES")

display(
    spectral_family_df.groupby("family")
    .size()
    .reset_index(name="feature_count")
)


# ============================================================

# %% Original notebook cell 241
# 3. FEATURE QUALITY AND VARIABILITY
# ============================================================

spectral_analysis_quality_df = pd.DataFrame([
    {
        "feature": feature,

        "family":
            spectral_feature_family(feature),

        "dtype":
            str(spectral_analysis_df[feature].dtype),

        "observations":
            len(spectral_analysis_df),

        "valid_values":
            int(spectral_analysis_df[feature].notna().sum()),

        "missing_values":
            int(spectral_analysis_df[feature].isna().sum()),

        "unique_values":
            int(spectral_analysis_df[feature].nunique()),

        "is_constant":
            bool(
                spectral_analysis_df[feature].nunique() <= 1
            ),

        "is_validation_metric":
            spectral_feature_family(feature)
            == "Energy Validation",

        "is_circular_angle":
            feature == "spectral_dominant_orientation_deg"
    }
    for feature in SPECTRAL_NUMERIC_FEATURES
])

spectral_constant_features = (
    spectral_analysis_quality_df.loc[
        spectral_analysis_quality_df["is_constant"],
        "feature"
    ].tolist()
)

spectral_variable_features = [
    feature
    for feature in SPECTRAL_NUMERIC_FEATURES
    if feature not in spectral_constant_features
]

# Validation errors are numerical diagnostics,
# not perceptual predictors.
SPECTRAL_VALIDATION_ONLY_FEATURES = [
    "spectral_parseval_error",
    "spectral_parseval_relative_error"
]

# Axial angles must not be interpreted as
# ordinary linear variables.
SPECTRAL_CIRCULAR_FEATURES = [
    "spectral_dominant_orientation_deg"
]

SPECTRAL_ASSOCIATION_FEATURES = [
    feature
    for feature in spectral_variable_features
    if feature not in (
        SPECTRAL_VALIDATION_ONLY_FEATURES
        + SPECTRAL_CIRCULAR_FEATURES
    )
]

spectral_analysis_quality_df[
    "included_in_linear_associations"
] = spectral_analysis_quality_df[
    "feature"
].isin(SPECTRAL_ASSOCIATION_FEATURES)

assert len(spectral_constant_features) == 2

assert spectral_analysis_quality_df[
    "missing_values"
].sum() == 0

save_spectral_analysis_table(
    spectral_analysis_quality_df,
    "007_spectral_analysis_quality.csv"
)

print("\nFEATURE QUALITY")

print("Constant features:", spectral_constant_features)
print("Variable features:", len(spectral_variable_features))

print(
    "Linear association features:",
    len(SPECTRAL_ASSOCIATION_FEATURES)
)

print(
    "Validation-only features:",
    SPECTRAL_VALIDATION_ONLY_FEATURES
)

print(
    "Circular features:",
    SPECTRAL_CIRCULAR_FEATURES
)


# ============================================================

# %% Original notebook cell 242
# 4. GLOBAL DESCRIPTIVE STATISTICS
# ============================================================

spectral_global_stats_df = pd.DataFrame([
    {
        "feature": feature,

        "family":
            spectral_feature_family(feature),

        "circular_angle":
            feature in SPECTRAL_CIRCULAR_FEATURES,

        **descriptive_statistics(
            spectral_analysis_df[feature]
        )
    }
    for feature in SPECTRAL_NUMERIC_FEATURES
])

save_spectral_analysis_table(
    spectral_global_stats_df,
    "008_global_spectral_statistics.csv"
)


CORE_SPECTRAL_METRICS = [

    "spectral_total_power",
    "spectral_ac_power",
    "spectral_dc_ratio",
    "spectral_ac_ratio",

    "spectral_entropy",
    "spectral_entropy_normalized",
    "spectral_energy_concentration",

    "spectral_flatness",
    "spectral_crest",

    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_skewness",
    "spectral_kurtosis",

    "spectral_rolloff_50",
    "spectral_rolloff_85",
    "spectral_rolloff_95",
    "spectral_rolloff_99",

    "spectral_very_low_band_ratio",
    "spectral_low_band_ratio",
    "spectral_mid_band_ratio",
    "spectral_high_band_ratio",

    "spectral_high_low_ratio",

    "spectral_radial_entropy",
    "spectral_radial_peak_frequency",

    "spectral_slope",
    "spectral_slope_r_squared",

    "spectral_orientation_entropy_normalized",
    "spectral_orientation_concentration",

    "spectral_phase_entropy_normalized",
    "spectral_phase_resultant_length",
    "spectral_phase_circular_variance",
    "spectral_phase_weighted_resultant_length"
]

assert set(CORE_SPECTRAL_METRICS).issubset(
    EXPECTED_SPECTRAL_KEYS
)

print("\nGLOBAL SPECTRAL STATISTICS")

display(
    spectral_global_stats_df.loc[
        spectral_global_stats_df["feature"].isin(
            CORE_SPECTRAL_METRICS
        ),
        [
            "feature",
            "mean",
            "std",
            "median",
            "min",
            "max"
        ]
    ]
)


# ============================================================

# %% Original notebook cell 243
# 5. GROUPED DESCRIPTIVE STATISTICS
# ============================================================

def grouped_spectral_statistics(
    frame,
    group_columns
):

    records = []

    grouper = (
        group_columns[0]
        if len(group_columns) == 1
        else group_columns
    )

    for keys, group in frame.groupby(
        grouper,
        dropna=False,
        sort=False
    ):

        if not isinstance(keys, tuple):
            keys = (keys,)

        identifiers = dict(
            zip(group_columns, keys)
        )

        for feature in SPECTRAL_NUMERIC_FEATURES:

            records.append({
                **identifiers,

                "feature": feature,

                "family":
                    spectral_feature_family(feature),

                "circular_angle":
                    feature in SPECTRAL_CIRCULAR_FEATURES,

                **descriptive_statistics(
                    group[feature]
                )
            })

    return pd.DataFrame(records)


spectral_dataset_stats_df = grouped_spectral_statistics(
    spectral_analysis_df,
    ["dataset"]
)

save_spectral_analysis_table(
    spectral_dataset_stats_df,
    "009_spectral_statistics_by_dataset.csv"
)


spectral_condition_stats_df = grouped_spectral_statistics(
    spectral_analysis_df,
    [
        "dataset",
        "condition_normalized",
        "pixel_condition_rank"
    ]
)

save_spectral_analysis_table(
    spectral_condition_stats_df,
    "010_spectral_statistics_by_condition.csv"
)


spectral_category_stats_df = grouped_spectral_statistics(
    spectral_analysis_df,
    ["category"]
)

save_spectral_analysis_table(
    spectral_category_stats_df,
    "011_spectral_statistics_by_category.csv"
)


spectral_dataset_category_stats_df = (
    grouped_spectral_statistics(
        spectral_analysis_df,
        ["dataset", "category"]
    )
)

save_spectral_analysis_table(
    spectral_dataset_category_stats_df,
    "012_spectral_statistics_by_dataset_category.csv"
)

print("\nGrouped spectral statistics completed.")


# ============================================================

# %% Original notebook cell 244
# 6. CONDITION-LEVEL SPECTRAL PROFILES
# ============================================================

spectral_condition_aggregations = {

    "images":
        ("image_path", "size"),

    "human_trials":
        ("human_trials", "sum"),

    "correct_responses":
        ("correct_responses", "sum")
}

for feature in SPECTRAL_NUMERIC_FEATURES:

    if feature in SPECTRAL_CIRCULAR_FEATURES:
        continue

    spectral_condition_aggregations[
        f"{feature}_mean"
    ] = (feature, "mean")

    spectral_condition_aggregations[
        f"{feature}_std"
    ] = (feature, "std")


spectral_condition_summary_df = (
    spectral_analysis_df
    .groupby([
        "dataset",
        "condition_normalized",
        "pixel_condition_rank",
        "pixel_condition_role"
    ])
    .agg(**spectral_condition_aggregations)
    .reset_index()
    .sort_values([
        "dataset",
        "pixel_condition_rank"
    ])
)

spectral_condition_summary_df["human_accuracy"] = (
    spectral_condition_summary_df["correct_responses"]
    / spectral_condition_summary_df["human_trials"]
)

spectral_condition_summary_df["human_accuracy_pct"] = (
    spectral_condition_summary_df["human_accuracy"]
    * 100
)

assert len(spectral_condition_summary_df) == 41

save_spectral_analysis_table(
    spectral_condition_summary_df,
    "013_spectral_condition_human_summary.csv"
)

print("\nCONDITION-LEVEL SPECTRAL PROFILES")

display(
    spectral_condition_summary_df[[
        "dataset",
        "condition_normalized",
        "spectral_centroid_mean",
        "spectral_entropy_normalized_mean",
        "spectral_very_low_band_ratio_mean",
        "spectral_high_band_ratio_mean",
        "human_accuracy_pct"
    ]]
)


# ============================================================

# %% Original notebook cell 245
# 7. GLOBAL HUMAN-SPECTRAL ASSOCIATIONS
# ============================================================

spectral_global_corr_df = correlation_analysis(
    spectral_analysis_df,
    SPECTRAL_ASSOCIATION_FEATURES,
    scope="all_images"
)

spectral_global_corr_df["family"] = (
    spectral_global_corr_df["feature"]
    .map(spectral_feature_family)
)

save_spectral_analysis_table(
    spectral_global_corr_df,
    "014_global_human_spectral_correlations.csv"
)

print("\nTOP GLOBAL HUMAN-SPECTRAL ASSOCIATIONS")

display(
    spectral_global_corr_df[[
        "feature",
        "family",
        "n",
        "pearson_r",
        "spearman_rho",
        "spearman_q"
    ]].head(20)
)


# ============================================================
# 8. GROUP-SPECIFIC CORRELATIONS
# ============================================================

def grouped_spectral_correlations(
    frame,
    group_column,
    features
):

    results = []

    for group_name, group in frame.groupby(
        group_column,
        sort=False
    ):

        result = correlation_analysis(
            group,
            features,
            scope=str(group_name)
        )

        result[group_column] = group_name

        result["family"] = (
            result["feature"]
            .map(spectral_feature_family)
        )

        results.append(result)

    return pd.concat(
        results,
        ignore_index=True
    )


spectral_dataset_corr_df = (
    grouped_spectral_correlations(
        spectral_analysis_df,
        "dataset",
        SPECTRAL_ASSOCIATION_FEATURES
    )
)

save_spectral_analysis_table(
    spectral_dataset_corr_df,
    "015_human_spectral_correlations_by_dataset.csv"
)


spectral_category_corr_df = (
    grouped_spectral_correlations(
        spectral_analysis_df,
        "category",
        SPECTRAL_ASSOCIATION_FEATURES
    )
)

save_spectral_analysis_table(
    spectral_category_corr_df,
    "016_human_spectral_correlations_by_category.csv"
)

print("\nTOP SPECTRAL ASSOCIATIONS BY DATASET")

display(
    spectral_dataset_corr_df.loc[
        spectral_dataset_corr_df["status"].eq("OK")
    ]
    .groupby("dataset", sort=False)
    .head(5)[[
        "dataset",
        "feature",
        "spearman_rho",
        "spearman_q"
    ]]
)


# ============================================================

# %% Original notebook cell 246
# 9. CONDITION-LEVEL CORRELATIONS
# ============================================================

spectral_condition_correlations = []

for dataset, group in (
    spectral_condition_summary_df.groupby("dataset")
):

    result = correlation_analysis(
        group,
        [
            f"{feature}_mean"
            for feature in SPECTRAL_ASSOCIATION_FEATURES
        ],
        scope=dataset
    )

    result["dataset"] = dataset

    result["family"] = (
        result["feature"]
        .str.removesuffix("_mean")
        .map(spectral_feature_family)
    )

    spectral_condition_correlations.append(result)


spectral_condition_corr_df = pd.concat(
    spectral_condition_correlations,
    ignore_index=True
)

save_spectral_analysis_table(
    spectral_condition_corr_df,
    "017_condition_level_spectral_correlations.csv"
)


# ============================================================
# 10. FREQUENCY BAND ANALYSIS
# ============================================================

FREQUENCY_BANDS = {

    "Very Low":
        "spectral_very_low_band_ratio",

    "Low":
        "spectral_low_band_ratio",

    "Mid":
        "spectral_mid_band_ratio",

    "High":
        "spectral_high_band_ratio"
}

frequency_band_records = []

for _, row in spectral_condition_summary_df.iterrows():

    for band, feature in FREQUENCY_BANDS.items():

        frequency_band_records.append({

            "dataset":
                row["dataset"],

            "condition_normalized":
                row["condition_normalized"],

            "condition_rank":
                row["pixel_condition_rank"],

            "condition_role":
                row["pixel_condition_role"],

            "frequency_band":
                band,

            "mean_energy_ratio":
                row[f"{feature}_mean"],

            "std_energy_ratio":
                row[f"{feature}_std"],

            "mean_energy_pct":
                row[f"{feature}_mean"] * 100,

            "human_accuracy":
                row["human_accuracy"],

            "human_accuracy_pct":
                row["human_accuracy_pct"],

            "images":
                row["images"],

            "human_trials":
                row["human_trials"]
        })


frequency_band_summary_df = pd.DataFrame(
    frequency_band_records
)

assert len(frequency_band_summary_df) == 41 * 4

assert np.allclose(
    frequency_band_summary_df.groupby([
        "dataset",
        "condition_normalized"
    ])["mean_energy_ratio"].sum(),
    1,
    atol=1e-8
)

save_spectral_analysis_table(
    frequency_band_summary_df,
    "018_frequency_band_human_summary.csv"
)


frequency_band_corr_df = (
    spectral_dataset_corr_df.loc[
        spectral_dataset_corr_df["feature"].isin(
            FREQUENCY_BANDS.values()
        )
    ].copy()
)

frequency_band_corr_df["frequency_band"] = (
    frequency_band_corr_df["feature"]
    .map({
        feature: band
        for band, feature in FREQUENCY_BANDS.items()
    })
)

save_spectral_analysis_table(
    frequency_band_corr_df,
    "019_frequency_band_human_correlations.csv"
)

print("\nFREQUENCY BAND ASSOCIATIONS")

display(
    frequency_band_corr_df.pivot(
        index="dataset",
        columns="frequency_band",
        values="spearman_rho"
    ).reindex(
        index=DATASET_ORDER,
        columns=list(FREQUENCY_BANDS)
    )
)


# ============================================================

# %% Original notebook cell 247
# 11. RADIAL POWER SPECTRUM ANALYSIS
# ============================================================

radial_bins = SPECTRAL_PARAMETERS["radial_bins"]

radial_edges = np.linspace(
    0,
    np.sqrt(0.5) + SPECTRAL_PARAMETERS["epsilon"],
    radial_bins + 1
)

radial_profile_records = []

for _, row in spectral_condition_summary_df.iterrows():

    for index in range(radial_bins):

        energy_feature = (
            f"spectral_radial_energy_{index:02d}"
        )

        power_feature = (
            f"spectral_radial_mean_power_{index:02d}"
        )

        radial_profile_records.append({

            "dataset":
                row["dataset"],

            "condition_normalized":
                row["condition_normalized"],

            "condition_rank":
                row["pixel_condition_rank"],

            "condition_role":
                row["pixel_condition_role"],

            "radial_bin":
                index,

            "frequency_lower":
                radial_edges[index],

            "frequency_upper":
                radial_edges[index + 1],

            "frequency_center":
                (
                    radial_edges[index]
                    + radial_edges[index + 1]
                ) / 2,

            "mean_energy_ratio":
                row[f"{energy_feature}_mean"],

            "std_energy_ratio":
                row[f"{energy_feature}_std"],

            "mean_radial_power":
                row[f"{power_feature}_mean"],

            "human_accuracy":
                row["human_accuracy"],

            "human_accuracy_pct":
                row["human_accuracy_pct"]
        })


spectral_radial_profile_df = pd.DataFrame(
    radial_profile_records
)

assert len(spectral_radial_profile_df) == (
    41 * radial_bins
)

assert np.allclose(
    spectral_radial_profile_df.groupby([
        "dataset",
        "condition_normalized"
    ])["mean_energy_ratio"].sum(),
    1,
    atol=1e-8
)

save_spectral_analysis_table(
    spectral_radial_profile_df,
    "020_radial_power_profiles.csv"
)


radial_human_corr_df = (
    spectral_dataset_corr_df.loc[
        spectral_dataset_corr_df["feature"].str.startswith(
            "spectral_radial_energy_"
        )
    ].copy()
)

radial_human_corr_df["radial_bin"] = (
    radial_human_corr_df["feature"]
    .str.rsplit("_", n=1)
    .str[-1]
    .astype(int)
)

radial_human_corr_df["frequency_center"] = (
    radial_human_corr_df["radial_bin"].map(
        lambda index:
            (
                radial_edges[index]
                + radial_edges[index + 1]
            ) / 2
    )
)

save_spectral_analysis_table(
    radial_human_corr_df,
    "021_radial_frequency_human_correlations.csv"
)

print("\nRADIAL FREQUENCY ASSOCIATIONS")

display(
    radial_human_corr_df.loc[
        radial_human_corr_df["status"].eq("OK")
    ]
    .sort_values(
        "abs_spearman_rho",
        ascending=False
    )
    .groupby("dataset", sort=False)
    .head(3)[[
        "dataset",
        "radial_bin",
        "frequency_center",
        "spearman_rho",
        "spearman_q"
    ]]
)


# ============================================================

# %% Original notebook cell 248
# 12. ORIENTATION AND PHASE PROFILES
# ============================================================

orientation_records = []
phase_records = []

orientation_bins = SPECTRAL_PARAMETERS[
    "orientation_bins"
]

phase_bins = SPECTRAL_PARAMETERS[
    "phase_bins"
]

orientation_edges = np.linspace(
    0,
    180,
    orientation_bins + 1
)

phase_edges = np.linspace(
    -np.pi,
    np.pi,
    phase_bins + 1
)

for _, row in spectral_condition_summary_df.iterrows():

    identifiers = {
        "dataset": row["dataset"],
        "condition_normalized":
            row["condition_normalized"],
        "condition_rank":
            row["pixel_condition_rank"],
        "human_accuracy_pct":
            row["human_accuracy_pct"]
    }

    for index in range(orientation_bins):

        feature = (
            f"spectral_orientation_energy_{index:02d}"
        )

        orientation_records.append({
            **identifiers,

            "orientation_bin": index,

            "angle_lower_deg":
                orientation_edges[index],

            "angle_upper_deg":
                orientation_edges[index + 1],

            "mean_energy_ratio":
                row[f"{feature}_mean"],

            "std_energy_ratio":
                row[f"{feature}_std"]
        })

    for index in range(phase_bins):

        feature = f"spectral_phase_bin_{index:02d}"

        phase_records.append({
            **identifiers,

            "phase_bin": index,

            "phase_lower_rad":
                phase_edges[index],

            "phase_upper_rad":
                phase_edges[index + 1],

            "mean_phase_frequency":
                row[f"{feature}_mean"],

            "std_phase_frequency":
                row[f"{feature}_std"]
        })


spectral_orientation_profile_df = pd.DataFrame(
    orientation_records
)

spectral_phase_profile_df = pd.DataFrame(
    phase_records
)

assert len(spectral_orientation_profile_df) == (
    41 * orientation_bins
)

assert len(spectral_phase_profile_df) == (
    41 * phase_bins
)

assert np.allclose(
    spectral_orientation_profile_df.groupby([
        "dataset",
        "condition_normalized"
    ])["mean_energy_ratio"].sum(),
    1,
    atol=1e-8
)

assert np.allclose(
    spectral_phase_profile_df.groupby([
        "dataset",
        "condition_normalized"
    ])["mean_phase_frequency"].sum(),
    1,
    atol=1e-8
)

save_spectral_analysis_table(
    spectral_orientation_profile_df,
    "022_orientation_energy_profiles.csv"
)

save_spectral_analysis_table(
    spectral_phase_profile_df,
    "023_fourier_phase_profiles.csv"
)


# ============================================================

# %% Original notebook cell 249
# 13. AXIAL CIRCULAR STATISTICS
# ============================================================

# Orientation angles have a period of 180 degrees.
# Ordinary arithmetic means are not appropriate.

circular_orientation_records = []

for keys, group in spectral_analysis_df.groupby([
    "dataset",
    "condition_normalized"
]):

    angles = np.deg2rad(
        group["spectral_dominant_orientation_deg"]
        .to_numpy(dtype=float)
    )

    weights = group[
        "spectral_orientation_concentration"
    ].to_numpy(dtype=float)

    valid = (
        np.isfinite(angles)
        & np.isfinite(weights)
        & (weights > 1e-12)
    )

    angles = angles[valid]
    weights = weights[valid]

    if len(angles) > 0:

        vector = np.mean(
            np.exp(2j * angles)
        )

        weighted_vector = (
            np.sum(
                weights * np.exp(2j * angles)
            )
            / weights.sum()
        )

        mean_angle = (
            float(
                np.degrees(
                    np.mod(
                        np.angle(vector) / 2,
                        np.pi
                    )
                )
            )
            if abs(vector) > 1e-12
            else np.nan
        )

        weighted_mean_angle = (
            float(
                np.degrees(
                    np.mod(
                        np.angle(weighted_vector) / 2,
                        np.pi
                    )
                )
            )
            if abs(weighted_vector) > 1e-12
            else np.nan
        )

        concentration = float(abs(vector))

        weighted_concentration = float(
            abs(weighted_vector)
        )

    else:

        mean_angle = np.nan
        weighted_mean_angle = np.nan
        concentration = np.nan
        weighted_concentration = np.nan

    circular_orientation_records.append({

        "dataset": keys[0],

        "condition_normalized": keys[1],

        "valid_images": len(angles),

        "axial_mean_orientation_deg":
            mean_angle,

        "axial_resultant_length":
            concentration,

        "axial_circular_variance":
            1 - concentration,

        "weighted_axial_mean_deg":
            weighted_mean_angle,

        "weighted_axial_resultant_length":
            weighted_concentration
    })


spectral_circular_orientation_df = pd.DataFrame(
    circular_orientation_records
)

assert len(spectral_circular_orientation_df) == 41

save_spectral_analysis_table(
    spectral_circular_orientation_df,
    "024_axial_circular_orientation_statistics.csv"
)


# ============================================================

# %% Original notebook cell 250
# 14. SPECTRAL FEATURE INTERDEPENDENCE
# ============================================================

spectral_pearson_matrix = (
    spectral_analysis_df[
        SPECTRAL_ASSOCIATION_FEATURES
    ]
    .corr(
        method="pearson",
        min_periods=3
    )
)

spectral_spearman_matrix = (
    spectral_analysis_df[
        SPECTRAL_ASSOCIATION_FEATURES
    ]
    .corr(
        method="spearman",
        min_periods=3
    )
)

save_spectral_analysis_table(
    spectral_pearson_matrix
    .rename_axis("feature")
    .reset_index(),
    "025_spectral_pearson_matrix.csv"
)

save_spectral_analysis_table(
    spectral_spearman_matrix
    .rename_axis("feature")
    .reset_index(),
    "026_spectral_spearman_matrix.csv"
)


spectral_redundancy_records = []

for i, feature_a in enumerate(
    SPECTRAL_ASSOCIATION_FEATURES
):

    for feature_b in (
        SPECTRAL_ASSOCIATION_FEATURES[i + 1:]
    ):

        pearson_value = spectral_pearson_matrix.loc[
            feature_a,
            feature_b
        ]

        spearman_value = spectral_spearman_matrix.loc[
            feature_a,
            feature_b
        ]

        if (
            abs(pearson_value) >= 0.95
            or abs(spearman_value) >= 0.95
        ):

            spectral_redundancy_records.append({

                "feature_a": feature_a,

                "feature_b": feature_b,

                "family_a":
                    spectral_feature_family(feature_a),

                "family_b":
                    spectral_feature_family(feature_b),

                "pearson_r": pearson_value,

                "spearman_rho": spearman_value
            })


spectral_redundancy_df = pd.DataFrame(
    spectral_redundancy_records,
    columns=[
        "feature_a",
        "feature_b",
        "family_a",
        "family_b",
        "pearson_r",
        "spearman_rho"
    ]
)

save_spectral_analysis_table(
    spectral_redundancy_df,
    "027_highly_correlated_spectral_features.csv"
)

print("\nSPECTRAL FEATURE INTERDEPENDENCE")

print(
    "Highly correlated pairs:",
    len(spectral_redundancy_df)
)


# ============================================================

# %% Original notebook cell 251
# 15. REFERENCE VS FINAL CONDITION COMPARISON
# ============================================================

spectral_reference_final_records = []

for dataset in DATASET_ORDER:

    subset = spectral_analysis_df.loc[
        spectral_analysis_df["dataset"].eq(dataset)
    ]

    reference = subset.loc[
        subset["pixel_condition_role"].eq("Reference")
    ]

    final = subset.loc[
        subset["pixel_condition_role"].eq("Final")
    ]

    assert not reference.empty
    assert not final.empty

    reference_accuracy = (
        reference["correct_responses"].sum()
        / reference["human_trials"].sum()
    )

    final_accuracy = (
        final["correct_responses"].sum()
        / final["human_trials"].sum()
    )

    for feature in SPECTRAL_NUMERIC_FEATURES:

        if feature in SPECTRAL_CIRCULAR_FEATURES:
            continue

        reference_mean = reference[feature].mean()
        final_mean = final[feature].mean()

        absolute_change = (
            final_mean - reference_mean
        )

        relative_change = (
            absolute_change
            / abs(reference_mean) * 100
            if abs(reference_mean) > 1e-10
            else np.nan
        )

        spectral_reference_final_records.append({

            "dataset": dataset,

            "feature": feature,

            "family":
                spectral_feature_family(feature),

            "reference_condition":
                CONDITION_ORDER[dataset][0],

            "final_condition":
                CONDITION_ORDER[dataset][-1],

            "reference_images":
                len(reference),

            "final_images":
                len(final),

            "reference_mean":
                reference_mean,

            "final_mean":
                final_mean,

            "absolute_change":
                absolute_change,

            "relative_change_pct":
                relative_change,

            "reference_human_accuracy":
                reference_accuracy,

            "final_human_accuracy":
                final_accuracy,

            "human_accuracy_change_pp":
                (final_accuracy - reference_accuracy)
                * 100
        })


spectral_reference_final_df = pd.DataFrame(
    spectral_reference_final_records
)

save_spectral_analysis_table(
    spectral_reference_final_df,
    "028_reference_final_spectral_comparison.csv"
)

print("\nREFERENCE VS FINAL SPECTRAL COMPARISON")

display(
    spectral_reference_final_df.loc[
        spectral_reference_final_df["feature"].isin([
            "spectral_centroid",
            "spectral_entropy_normalized",
            "spectral_very_low_band_ratio",
            "spectral_high_band_ratio"
        ]),
        [
            "dataset",
            "feature",
            "reference_mean",
            "final_mean",
            "human_accuracy_change_pp"
        ]
    ]
)


# ============================================================

# %% Original notebook cell 252
# 16. CATEGORY-CONTROLLED SPECTRAL COMPARISON
# ============================================================

# Reference and final conditions are compared
# within the same dataset and object category.
#
# No artificial image pairing is performed.
# Inference remains exploratory.

spectral_category_comparison_records = []

for dataset in tqdm(
    DATASET_ORDER,
    desc="Category-controlled spectral comparisons"
):

    subset = spectral_analysis_df.loc[
        spectral_analysis_df["dataset"].eq(dataset)
    ]

    for category, group in subset.groupby("category"):

        reference = group.loc[
            group["pixel_condition_role"].eq("Reference")
        ]

        final = group.loc[
            group["pixel_condition_role"].eq("Final")
        ]

        assert not reference.empty
        assert not final.empty

        reference_accuracy = (
            reference["correct_responses"].sum()
            / reference["human_trials"].sum()
        )

        final_accuracy = (
            final["correct_responses"].sum()
            / final["human_trials"].sum()
        )

        for feature in SPECTRAL_ASSOCIATION_FEATURES:

            ref_values = (
                reference[feature]
                .dropna()
                .to_numpy(dtype=float)
            )

            final_values = (
                final[feature]
                .dropna()
                .to_numpy(dtype=float)
            )

            n_ref = len(ref_values)
            n_final = len(final_values)

            assert n_ref >= 2
            assert n_final >= 2

            reference_mean = float(
                ref_values.mean()
            )

            final_mean = float(
                final_values.mean()
            )

            effect_size = hedges_g_independent(
                ref_values,
                final_values
            )

            result = mannwhitneyu(
                final_values,
                ref_values,
                alternative="two-sided",
                method="auto"
            )

            rank_biserial = (
                2 * float(result.statistic)
                / (n_ref * n_final)
                - 1
            )

            spectral_category_comparison_records.append({

                "dataset": dataset,

                "category": category,

                "feature": feature,

                "family":
                    spectral_feature_family(feature),

                "reference_images": n_ref,

                "final_images": n_final,

                "reference_mean": reference_mean,

                "final_mean": final_mean,

                "reference_median":
                    float(np.median(ref_values)),

                "final_median":
                    float(np.median(final_values)),

                "absolute_change":
                    final_mean - reference_mean,

                "hedges_g":
                    effect_size,

                "mannwhitney_u":
                    float(result.statistic),

                "mannwhitney_p":
                    float(result.pvalue),

                "rank_biserial":
                    rank_biserial,

                "reference_human_accuracy":
                    reference_accuracy,

                "final_human_accuracy":
                    final_accuracy,

                "human_accuracy_change_pp":
                    (final_accuracy - reference_accuracy)
                    * 100
            })


spectral_category_comparison_df = pd.DataFrame(
    spectral_category_comparison_records
)

spectral_category_comparison_df["mannwhitney_q"] = (
    spectral_bh_adjust(
        spectral_category_comparison_df["mannwhitney_p"]
    )
)

spectral_category_comparison_df[
    "mannwhitney_significant_fdr"
] = (
    spectral_category_comparison_df["mannwhitney_q"]
    .lt(0.05)
)

spectral_category_comparison_df["abs_hedges_g"] = (
    spectral_category_comparison_df["hedges_g"].abs()
)

spectral_category_comparison_df["effect_size_class"] = (
    spectral_category_comparison_df["hedges_g"]
    .map(classify_hedges_g)
)

assert len(spectral_category_comparison_df) == (
    6 * 16 * len(SPECTRAL_ASSOCIATION_FEATURES)
)

assert not spectral_category_comparison_df.duplicated([
    "dataset",
    "category",
    "feature"
]).any()

assert spectral_category_comparison_df[
    "mannwhitney_q"
].between(0, 1).all()

assert spectral_category_comparison_df[
    "rank_biserial"
].between(
    -1.000001,
    1.000001
).all()

save_spectral_analysis_table(
    spectral_category_comparison_df,
    "029_category_controlled_spectral_comparison.csv"
)


spectral_category_effect_summary_df = (
    spectral_category_comparison_df
    .groupby([
        "dataset",
        "family"
    ])
    .agg(

        comparisons=(
            "feature",
            "size"
        ),

        valid_hedges_g=(
            "hedges_g",
            "count"
        ),

        median_abs_hedges_g=(
            "abs_hedges_g",
            "median"
        ),

        mean_abs_hedges_g=(
            "abs_hedges_g",
            "mean"
        ),

        significant_mannwhitney_tests=(
            "mannwhitney_significant_fdr",
            "sum"
        )
    )
    .reset_index()
)

save_spectral_analysis_table(
    spectral_category_effect_summary_df,
    "030_category_controlled_spectral_effect_summary.csv"
)

print("\nCATEGORY-CONTROLLED SPECTRAL COMPARISONS")

print(
    "Total comparisons:",
    len(spectral_category_comparison_df)
)

print(
    "Significant comparisons after FDR:",
    spectral_category_comparison_df[
        "mannwhitney_significant_fdr"
    ].sum()
)

display(
    spectral_category_comparison_df
    .sort_values(
        "abs_hedges_g",
        ascending=False
    )[[
        "dataset",
        "category",
        "feature",
        "hedges_g",
        "rank_biserial",
        "mannwhitney_q",
        "human_accuracy_change_pp"
    ]].head(20)
)


# ============================================================

# %% Original notebook cell 253
# 17. SPECTRAL FEATURE FAMILY ASSOCIATIONS
# ============================================================

spectral_family_summary_df = (
    spectral_global_corr_df.loc[
        spectral_global_corr_df["status"].eq("OK")
    ]
    .groupby("family")
    .agg(

        valid_features=(
            "feature",
            "size"
        ),

        mean_abs_spearman=(
            "abs_spearman_rho",
            "mean"
        ),

        median_abs_spearman=(
            "abs_spearman_rho",
            "median"
        ),

        max_abs_spearman=(
            "abs_spearman_rho",
            "max"
        ),

        mean_abs_pearson=(
            "abs_pearson_r",
            "mean"
        ),

        max_abs_pearson=(
            "abs_pearson_r",
            "max"
        )
    )
    .reset_index()
    .sort_values(
        "mean_abs_spearman",
        ascending=False
    )
)

save_spectral_analysis_table(
    spectral_family_summary_df,
    "031_spectral_family_association_summary.csv"
)

print("\nSPECTRAL FEATURE FAMILY ASSOCIATIONS")

display(spectral_family_summary_df)


# ============================================================
# 18. PIXEL VS SPATIAL VS SPECTRAL ASSOCIATIONS
# ============================================================

ALL_NUMERIC_ASSOCIATION_FEATURES = sorted(

    set(PIXEL_NUMERIC_FEATURES)

    | set(SPATIAL_NUMERIC_FEATURES)

    | set(SPECTRAL_ASSOCIATION_FEATURES)
)


def combined_feature_type(feature):

    if feature in EXPECTED_PIXEL_KEYS:
        return "Pixel"

    if feature in EXPECTED_SPATIAL_KEYS:
        return "Spatial"

    if feature in EXPECTED_SPECTRAL_KEYS:
        return "Spectral"

    return "Other"


all_image_human_corr_df = correlation_analysis(
    spectral_analysis_df,
    ALL_NUMERIC_ASSOCIATION_FEATURES,
    scope="all_image_feature_types"
)

all_image_human_corr_df["feature_type"] = (
    all_image_human_corr_df["feature"]
    .map(combined_feature_type)
)

assert not all_image_human_corr_df[
    "feature_type"
].eq("Other").any()

save_spectral_analysis_table(
    all_image_human_corr_df,
    "032_combined_image_human_correlations.csv"
)


all_feature_type_comparison_df = (
    all_image_human_corr_df.loc[
        all_image_human_corr_df["status"].eq("OK")
    ]
    .groupby("feature_type")
    .agg(

        valid_features=(
            "feature",
            "size"
        ),

        mean_abs_spearman=(
            "abs_spearman_rho",
            "mean"
        ),

        median_abs_spearman=(
            "abs_spearman_rho",
            "median"
        ),

        max_abs_spearman=(
            "abs_spearman_rho",
            "max"
        ),

        mean_abs_pearson=(
            "abs_pearson_r",
            "mean"
        ),

        max_abs_pearson=(
            "abs_pearson_r",
            "max"
        )
    )
    .reset_index()
)

save_spectral_analysis_table(
    all_feature_type_comparison_df,
    "033_pixel_spatial_spectral_comparison.csv"
)

print("\nPIXEL VS SPATIAL VS SPECTRAL")

display(all_feature_type_comparison_df)

display(
    all_image_human_corr_df[[
        "feature",
        "feature_type",
        "pearson_r",
        "spearman_rho",
        "spearman_q"
    ]].head(25)
)


# ============================================================

# %% Original notebook cell 254
# 19. WITHIN-CONDITION SPECTRAL ASSOCIATIONS
# ============================================================

# Global associations may reflect experimental
# condition differences.
#
# Center features and human accuracy within
# dataset, condition and category.

control_group_columns = [
    "dataset",
    "condition_normalized",
    "category"
]

within_condition_records = []

for dataset in DATASET_ORDER:

    subset = spectral_analysis_df.loc[
        spectral_analysis_df["dataset"].eq(dataset)
    ].copy()

    selected_columns = (
        SPECTRAL_ASSOCIATION_FEATURES
        + ["human_accuracy"]
    )

    group_means = (
        subset.groupby(
            control_group_columns
        )[selected_columns]
        .transform("mean")
    )

    centered = (
        subset[selected_columns]
        - group_means
    )

    result = correlation_analysis(
        centered,
        SPECTRAL_ASSOCIATION_FEATURES,
        scope=dataset
    )

    result["dataset"] = dataset

    result["family"] = (
        result["feature"]
        .map(spectral_feature_family)
    )

    result["control_variables"] = (
        "dataset, condition, category"
    )

    within_condition_records.append(result)


spectral_within_condition_corr_df = pd.concat(
    within_condition_records,
    ignore_index=True
)

save_spectral_analysis_table(
    spectral_within_condition_corr_df,
    "034_within_condition_spectral_associations.csv"
)

print("\nWITHIN-CONDITION SPECTRAL ASSOCIATIONS")

display(
    spectral_within_condition_corr_df.loc[
        spectral_within_condition_corr_df[
            "status"
        ].eq("OK")
    ]
    .groupby("dataset", sort=False)
    .head(5)[[
        "dataset",
        "feature",
        "pearson_r",
        "spearman_rho",
        "spearman_q"
    ]]
)


# ============================================================

# %% Original notebook cell 255
# 20. EXPLORATORY RADIAL FREQUENCY CANDIDATES
# ============================================================

# These are exploratory frequency candidates,
# not optimized frequency bands.
#
# They must not be used for held-out model
# evaluation without training-only selection.

spectral_frequency_candidates_df = (
    spectral_within_condition_corr_df.loc[

        spectral_within_condition_corr_df[
            "feature"
        ].str.startswith(
            "spectral_radial_energy_"
        )

        & spectral_within_condition_corr_df[
            "status"
        ].eq("OK")

    ].copy()
)

spectral_frequency_candidates_df["radial_bin"] = (
    spectral_frequency_candidates_df["feature"]
    .str.rsplit("_", n=1)
    .str[-1]
    .astype(int)
)

spectral_frequency_candidates_df[
    "frequency_lower"
] = (
    spectral_frequency_candidates_df["radial_bin"]
    .map(lambda index: radial_edges[index])
)

spectral_frequency_candidates_df[
    "frequency_upper"
] = (
    spectral_frequency_candidates_df["radial_bin"]
    .map(lambda index: radial_edges[index + 1])
)

spectral_frequency_candidates_df[
    "frequency_center"
] = (
    (
        spectral_frequency_candidates_df[
            "frequency_lower"
        ]

        + spectral_frequency_candidates_df[
            "frequency_upper"
        ]
    ) / 2
)

spectral_frequency_candidates_df[
    "association_direction"
] = np.where(

    spectral_frequency_candidates_df[
        "spearman_rho"
    ] > 0,

    "Positive",

    np.where(
        spectral_frequency_candidates_df[
            "spearman_rho"
        ] < 0,
        "Negative",
        "Zero"
    )
)

spectral_frequency_candidates_df = (
    spectral_frequency_candidates_df
    .sort_values(
        ["dataset", "abs_spearman_rho"],
        ascending=[True, False]
    )
)

spectral_frequency_candidates_df[
    "exploratory_rank"
] = (
    spectral_frequency_candidates_df
    .groupby("dataset")
    .cumcount()
    + 1
)

spectral_frequency_candidates_df[
    "optimization_validated"
] = False

save_spectral_analysis_table(
    spectral_frequency_candidates_df,
    "035_exploratory_radial_frequency_candidates.csv"
)

print("\nEXPLORATORY RADIAL FREQUENCY CANDIDATES")

display(
    spectral_frequency_candidates_df
    .groupby("dataset", sort=False)
    .head(5)[[
        "dataset",
        "exploratory_rank",
        "frequency_lower",
        "frequency_upper",
        "spearman_rho",
        "spearman_q",
        "association_direction"
    ]]
)


# ============================================================

# %% Original notebook cell 256
# 21. FINAL VALIDATION
# ============================================================

assert len(spectral_analysis_df) == 7360

assert len(EXPECTED_PIXEL_KEYS) == 112
assert len(EXPECTED_SPATIAL_KEYS) == 133
assert len(EXPECTED_SPECTRAL_KEYS) == 162

assert len(ALL_IMAGE_FEATURE_KEYS) == 407

assert ALL_IMAGE_FEATURE_KEYS.issubset(
    spectral_analysis_df.columns
)

assert len(spectral_condition_summary_df) == 41

assert spectral_condition_summary_df[
    "images"
].sum() == 7360

assert spectral_condition_summary_df[
    "human_trials"
].sum() == 29440

assert spectral_condition_summary_df[
    "correct_responses"
].sum() == 17069

assert spectral_dataset_corr_df[
    "dataset"
].nunique() == 6

assert spectral_category_corr_df[
    "category"
].nunique() == 16

assert len(all_feature_type_comparison_df) == 3

assert len(spectral_statistics_tables) == 30

assert len(
    set(spectral_statistics_tables)
) == 30

for filename in spectral_statistics_tables:

    path = SPECTRAL_TABLES_DIR / filename

    assert path.is_file(), filename

    assert path.stat().st_size > 0, filename


# ============================================================
# 22. SPECTRAL STATISTICS READINESS
# ============================================================

elapsed_seconds = (
    time.perf_counter() - start
)

spectral_statistics_readiness = {

    "spectral_statistics_ready":
        True,

    "spectral_extraction_ready":
        True,

    "images":
        len(spectral_analysis_df),

    "pixel_features_preserved":
        len(EXPECTED_PIXEL_KEYS),

    "spatial_features_preserved":
        len(EXPECTED_SPATIAL_KEYS),

    "spectral_features_preserved":
        len(EXPECTED_SPECTRAL_KEYS),

    "combined_feature_count":
        len(ALL_IMAGE_FEATURE_KEYS),

    "spectral_feature_families":
        int(spectral_family_df["family"].nunique()),

    "constant_spectral_features":
        len(spectral_constant_features),

    "constant_feature_names":
        spectral_constant_features,

    "variable_spectral_features":
        len(spectral_variable_features),

    "spectral_linear_association_features":
        len(SPECTRAL_ASSOCIATION_FEATURES),

    "validation_only_features":
        SPECTRAL_VALIDATION_ONLY_FEATURES,

    "circular_angle_features":
        SPECTRAL_CIRCULAR_FEATURES,

    "datasets":
        int(spectral_analysis_df["dataset"].nunique()),

    "categories":
        int(spectral_analysis_df["category"].nunique()),

    "conditions":
        len(spectral_condition_summary_df),

    "human_trials":
        int(spectral_analysis_df["human_trials"].sum()),

    "correct_responses":
        int(spectral_analysis_df["correct_responses"].sum()),

    "correlation_methods": [
        "Pearson",
        "Spearman"
    ],

    "multiple_testing_correction":
        "Benjamini-Hochberg",

    "correlation_inference":
        "Exploratory",

    "frequency_band_analysis":
        True,

    "radial_power_analysis":
        True,

    "orientation_energy_analysis":
        True,

    "fourier_phase_analysis":
        True,

    "axial_circular_statistics":
        True,

    "category_controlled_comparison":
        True,

    "matched_source_comparison":
        False,

    "category_controlled_test":
        "Mann-Whitney U",

    "effect_size_methods": [
        "Hedges g",
        "Rank-biserial correlation"
    ],

    "category_comparisons":
        len(spectral_category_comparison_df),

    "significant_category_comparisons_fdr":
        int(
            spectral_category_comparison_df[
                "mannwhitney_significant_fdr"
            ].sum()
        ),

    "undefined_hedges_g":
        int(
            spectral_category_comparison_df[
                "hedges_g"
            ].isna().sum()
        ),

    "highly_correlated_spectral_pairs":
        len(spectral_redundancy_df),

    "pixel_spatial_spectral_comparison":
        True,

    "within_condition_associations":
        True,

    "within_condition_control_variables": [
        "dataset",
        "condition",
        "category"
    ],

    "exploratory_frequency_candidates":
        len(spectral_frequency_candidates_df),

    "statistical_independence_proven":
        False,

    "predictive_performance_evaluated":
        False,

    "adaptive_optimization_validated":
        False,

    "saved_tables":
        len(spectral_statistics_tables),

    "table_names":
        spectral_statistics_tables,

    "features_removed":
        False,

    "image_decode_required":
        False,

    "resize_applied":
        False,

    "elapsed_seconds":
        round(elapsed_seconds, 2),

    "next_phase":
        "Spectral feature visualization"
}


SPECTRAL_STATISTICS_READINESS_PATH = (
    SPECTRAL_DIR
    / "spectral_statistics_readiness.json"
)

SPECTRAL_STATISTICS_READINESS_PATH.write_text(
    json.dumps(
        spectral_statistics_readiness,
        indent=2,
        ensure_ascii=False,
        allow_nan=False
    ),
    encoding="utf-8"
)


# ============================================================

# %% Original notebook cell 257
# 23. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("SPECTRAL STATISTICAL ANALYSIS SUMMARY")
print("=" * 70)

for key, value in (
    spectral_statistics_readiness.items()
):

    if key != "table_names":

        print(
            f"{key:<45}: {value}"
        )

print("\nSAVED TABLES")

for filename in spectral_statistics_tables:

    print("✓", filename)

print("\n✓ Spectral descriptive statistics completed.")

print("✓ Human-spectral associations calculated.")

print("✓ Frequency band profiles calculated.")

print("✓ Radial power profiles calculated.")

print("✓ Orientation and phase profiles calculated.")

print("✓ Axial circular statistics calculated.")

print("✓ Category-controlled comparisons completed.")

print("✓ Multiple testing correction applied.")

print("✓ Pixel, spatial and spectral features compared.")

print("✓ Within-condition associations calculated.")

print("✓ Exploratory frequency candidates identified.")

print("✓ All 407 image features preserved.")

print("✓ No images reprocessed.")

print("\nNEXT: Spectral Feature Visualization")

print("=" * 70)
