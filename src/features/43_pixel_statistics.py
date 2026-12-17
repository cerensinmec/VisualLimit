# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 162

# ============================================================
# 43 — PIXEL FEATURE STATISTICAL ANALYSIS
# VisualLimit
# ============================================================

import json
import time
import warnings

import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr
from IPython.display import display

start = time.perf_counter()

# ============================================================
# 1. READINESS VALIDATION
# ============================================================

assert pixel_extraction_readiness["pixel_extraction_ready"]
assert len(pixel_features_df) == 7360
assert len(pixel_benchmark_df) == 7360

assert not pixel_benchmark_df.duplicated(IP_KEYS).any()
assert pixel_benchmark_df["human_trials"].sum() == 29440

analysis_df = pixel_benchmark_df.copy()

PIXEL_NUMERIC_FEATURES = sorted([
    column
    for column in EXPECTED_PIXEL_KEYS
    if pd.api.types.is_numeric_dtype(analysis_df[column])
    and not pd.api.types.is_bool_dtype(analysis_df[column])
])

saved_tables = []

def save_analysis_table(frame, filename):

    path = IP_TABLES_DIR / filename

    save_pixel_table(frame, path)

    saved_tables.append(filename)

    return path

print("=" * 65)
print("PIXEL FEATURE STATISTICAL ANALYSIS")
print("=" * 65)

print("Images:", len(analysis_df))
print("Numeric features:", len(PIXEL_NUMERIC_FEATURES))


# ============================================================
# 2. FEATURE QUALITY AND COMPLETENESS
# ============================================================

quality_records = []

for feature in sorted(EXPECTED_PIXEL_KEYS):

    series = analysis_df[feature]

    quality_records.append({
        "feature": feature,
        "dtype": str(series.dtype),
        "observations": len(series),
        "valid_values": int(series.notna().sum()),
        "missing_values": int(series.isna().sum()),
        "missing_pct": float(series.isna().mean() * 100),
        "unique_values": int(series.nunique()),
        "is_constant": bool(series.nunique() <= 1)
    })

pixel_quality_df = pd.DataFrame(quality_records)

save_analysis_table(
    pixel_quality_df,
    "005_pixel_feature_quality.csv"
)

constant_features = pixel_quality_df.loc[
    pixel_quality_df["is_constant"],
    "feature"
].tolist()

print("\nFEATURE QUALITY")
print("Total features:", len(pixel_quality_df))
print("Constant features:", len(constant_features))

display(pixel_quality_df.head(15))


# ============================================================

# %% Original notebook cell 163
# 3. IMAGE DIMENSION DISTRIBUTION
# ============================================================

dimension_df = (
    analysis_df
    .groupby(
        ["width", "height", "resolution", "aspect_ratio"],
        dropna=False
    )
    .size()
    .reset_index(name="image_count")
)

dimension_df["image_pct"] = (
    dimension_df["image_count"] / len(analysis_df) * 100
)

dimension_df = dimension_df.sort_values(
    "image_count",
    ascending=False
)

save_analysis_table(
    dimension_df,
    "006_image_dimension_distribution.csv"
)

dimension_dataset_df = (
    analysis_df
    .groupby(
        ["dataset", "width", "height", "resolution"],
        dropna=False
    )
    .size()
    .reset_index(name="image_count")
)

save_analysis_table(
    dimension_dataset_df,
    "007_dimensions_by_dataset.csv"
)

print("\nIMAGE DIMENSIONS")
display(dimension_df)


# ============================================================
# 4. NATIVE CHANNEL AND COLOR STRUCTURE
# ============================================================

channel_distribution_df = (
    analysis_df
    .groupby(
        [
            "dataset",
            "native_mode",
            "native_channels",
            "native_dtype",
            "bit_depth_per_channel"
        ],
        dropna=False
    )
    .size()
    .reset_index(name="image_count")
)

channel_distribution_df["dataset_image_pct"] = (
    channel_distribution_df["image_count"]
    / channel_distribution_df.groupby("dataset")[
        "image_count"
    ].transform("sum")
    * 100
)

save_analysis_table(
    channel_distribution_df,
    "008_native_channel_distribution.csv"
)

color_structure_df = (
    analysis_df
    .groupby("dataset")
    .agg(
        images=("image_path", "size"),
        native_grayscale=("is_native_grayscale", "sum"),
        achromatic_images=("is_achromatic", "sum"),
        constant_images=("is_constant_image", "sum"),
        mean_colorfulness=("colorfulness", "mean"),
        mean_saturation=("saturation_mean", "mean")
    )
    .reset_index()
)

color_structure_df["achromatic_pct"] = (
    color_structure_df["achromatic_images"]
    / color_structure_df["images"] * 100
)

color_structure_df["native_grayscale_pct"] = (
    color_structure_df["native_grayscale"]
    / color_structure_df["images"] * 100
)

save_analysis_table(
    color_structure_df,
    "009_color_structure_by_dataset.csv"
)

print("\nCHANNEL AND COLOR STRUCTURE")
display(channel_distribution_df)
display(color_structure_df)


# ============================================================

# %% Original notebook cell 164
# 5. GLOBAL DESCRIPTIVE STATISTICS
# ============================================================

def descriptive_statistics(series):

    values = pd.to_numeric(
        series, errors="coerce"
    ).dropna()

    if values.empty:
        return {
            "n": 0,
            "missing": len(series)
        }

    return {
        "n": int(len(values)),
        "missing": int(series.isna().sum()),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "variance": float(values.var(ddof=1)),
        "min": float(values.min()),
        "p01": float(values.quantile(0.01)),
        "p05": float(values.quantile(0.05)),
        "p25": float(values.quantile(0.25)),
        "median": float(values.median()),
        "p75": float(values.quantile(0.75)),
        "p95": float(values.quantile(0.95)),
        "p99": float(values.quantile(0.99)),
        "max": float(values.max()),
        "iqr": float(
            values.quantile(0.75)
            - values.quantile(0.25)
        ),
        "skewness": float(values.skew()),
        "kurtosis": float(values.kurt())
    }

pixel_global_stats_df = pd.DataFrame([
    {
        "feature": feature,
        **descriptive_statistics(analysis_df[feature])
    }
    for feature in PIXEL_NUMERIC_FEATURES
])

save_analysis_table(
    pixel_global_stats_df,
    "010_global_pixel_statistics.csv"
)

print("\nGLOBAL PIXEL STATISTICS")

display(
    pixel_global_stats_df.loc[
        pixel_global_stats_df["feature"].isin([
            "gray_mean",
            "gray_std",
            "gray_dynamic_range",
            "gray_skewness",
            "gray_kurtosis",
            "colorfulness",
            "saturation_mean"
        ])
    ]
)


# ============================================================
# 6. GROUPED DESCRIPTIVE STATISTICS
# ============================================================

def grouped_pixel_statistics(frame, group_columns):

    records = []

    grouper = (
        group_columns[0]
        if len(group_columns) == 1
        else group_columns
    )

    for group_keys, group in frame.groupby(
        grouper,
        dropna=False,
        sort=False
    ):

        if not isinstance(group_keys, tuple):
            group_keys = (group_keys,)

        identifiers = dict(
            zip(group_columns, group_keys)
        )

        for feature in PIXEL_NUMERIC_FEATURES:

            records.append({
                **identifiers,
                "feature": feature,
                **descriptive_statistics(group[feature])
            })

    return pd.DataFrame(records)


pixel_dataset_stats_df = grouped_pixel_statistics(
    analysis_df,
    ["dataset"]
)

save_analysis_table(
    pixel_dataset_stats_df,
    "011_pixel_statistics_by_dataset.csv"
)

pixel_condition_stats_df = grouped_pixel_statistics(
    analysis_df,
    [
        "dataset",
        "condition_normalized",
        "pixel_condition_rank"
    ]
)

save_analysis_table(
    pixel_condition_stats_df,
    "012_pixel_statistics_by_condition.csv"
)

pixel_category_stats_df = grouped_pixel_statistics(
    analysis_df,
    ["category"]
)

save_analysis_table(
    pixel_category_stats_df,
    "013_pixel_statistics_by_category.csv"
)

pixel_dataset_category_stats_df = grouped_pixel_statistics(
    analysis_df,
    ["dataset", "category"]
)

save_analysis_table(
    pixel_dataset_category_stats_df,
    "014_pixel_statistics_by_dataset_category.csv"
)

print("\nGrouped descriptive statistics completed.")


# ============================================================

# %% Original notebook cell 165
# 7. CONDITION-LEVEL HUMAN PERFORMANCE
# ============================================================

CORE_PIXEL_METRICS = [
    "gray_mean",
    "gray_std",
    "gray_variance",
    "gray_dynamic_range",
    "gray_robust_range",
    "gray_iqr",
    "gray_skewness",
    "gray_kurtosis",
    "gray_black_ratio",
    "gray_white_ratio",
    "gray_near_black_ratio",
    "gray_near_white_ratio",
    "colorfulness",
    "saturation_mean",
    "saturation_std",
    "value_mean",
    "value_std"
]

assert set(CORE_PIXEL_METRICS).issubset(
    analysis_df.columns
)

condition_aggregations = {
    "images": ("image_path", "size"),
    "human_trials": ("human_trials", "sum"),
    "correct_responses": ("correct_responses", "sum")
}

for feature in CORE_PIXEL_METRICS:

    condition_aggregations[
        f"{feature}_mean"
    ] = (feature, "mean")

    condition_aggregations[
        f"{feature}_std"
    ] = (feature, "std")

pixel_condition_summary_df = (
    analysis_df
    .groupby([
        "dataset",
        "condition_normalized",
        "pixel_condition_rank",
        "pixel_condition_role"
    ])
    .agg(**condition_aggregations)
    .reset_index()
    .sort_values([
        "dataset",
        "pixel_condition_rank"
    ])
)

pixel_condition_summary_df["human_accuracy"] = (
    pixel_condition_summary_df["correct_responses"]
    / pixel_condition_summary_df["human_trials"]
)

pixel_condition_summary_df["human_accuracy_pct"] = (
    pixel_condition_summary_df["human_accuracy"] * 100
)

assert len(pixel_condition_summary_df) == 41

save_analysis_table(
    pixel_condition_summary_df,
    "015_pixel_condition_human_summary.csv"
)

print("\nCONDITION-LEVEL HUMAN PERFORMANCE")

display(
    pixel_condition_summary_df[[
        "dataset",
        "condition_normalized",
        "images",
        "gray_mean_mean",
        "gray_std_mean",
        "human_accuracy_pct"
    ]]
)


# ============================================================

# %% Original notebook cell 166
# 8. MULTIPLE TESTING CORRECTION
# Benjamini-Hochberg FDR
# ============================================================

def benjamini_hochberg(p_values):

    values = np.asarray(
        p_values, dtype=float
    )

    adjusted = np.full(
        len(values), np.nan
    )

    valid_indices = np.flatnonzero(
        np.isfinite(values)
    )

    if len(valid_indices) == 0:
        return adjusted

    valid_p = values[valid_indices]

    order = np.argsort(valid_p)

    sorted_p = valid_p[order]

    m = len(sorted_p)

    corrected = (
        sorted_p * m / np.arange(1, m + 1)
    )

    corrected = np.minimum.accumulate(
        corrected[::-1]
    )[::-1]

    corrected = np.clip(corrected, 0, 1)

    adjusted[valid_indices[order]] = corrected

    return adjusted


# ============================================================
# 9. CORRELATION ENGINE
# ============================================================

def correlation_analysis(
    frame,
    features,
    target="human_accuracy",
    scope="global"
):

    records = []

    for feature in features:

        subset = (
            frame[[feature, target]]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )

        n = len(subset)

        result = {
            "scope": scope,
            "feature": feature,
            "target": target,
            "n": n,
            "pearson_r": np.nan,
            "pearson_p": np.nan,
            "spearman_rho": np.nan,
            "spearman_p": np.nan,
            "status": "OK"
        }

        if n < 3:

            result["status"] = "INSUFFICIENT_DATA"

        elif (
            subset[feature].nunique() <= 1
            or subset[target].nunique() <= 1
        ):

            result["status"] = "CONSTANT_VARIABLE"

        else:

            with warnings.catch_warnings():

                warnings.simplefilter("ignore")

                pearson = pearsonr(
                    subset[feature],
                    subset[target]
                )

                spearman = spearmanr(
                    subset[feature],
                    subset[target]
                )

            result.update({
                "pearson_r": float(pearson.statistic),
                "pearson_p": float(pearson.pvalue),
                "spearman_rho": float(spearman.statistic),
                "spearman_p": float(spearman.pvalue)
            })

        records.append(result)

    result_df = pd.DataFrame(records)

    result_df["pearson_q"] = benjamini_hochberg(
        result_df["pearson_p"]
    )

    result_df["spearman_q"] = benjamini_hochberg(
        result_df["spearman_p"]
    )

    result_df["abs_pearson_r"] = (
        result_df["pearson_r"].abs()
    )

    result_df["abs_spearman_rho"] = (
        result_df["spearman_rho"].abs()
    )

    result_df["pearson_fdr_significant"] = (
        result_df["pearson_q"] < 0.05
    )

    result_df["spearman_fdr_significant"] = (
        result_df["spearman_q"] < 0.05
    )

    return result_df.sort_values(
        "abs_spearman_rho",
        ascending=False,
        na_position="last"
    )


# ============================================================

# %% Original notebook cell 167
# 10. GLOBAL HUMAN-PIXEL CORRELATIONS
# ============================================================

pixel_global_corr_df = correlation_analysis(
    analysis_df,
    PIXEL_NUMERIC_FEATURES,
    scope="all_images"
)

save_analysis_table(
    pixel_global_corr_df,
    "016_global_human_pixel_correlations.csv"
)

print("\nGLOBAL HUMAN-PIXEL CORRELATIONS")

display(
    pixel_global_corr_df[[
        "feature",
        "n",
        "pearson_r",
        "spearman_rho",
        "pearson_q",
        "spearman_q"
    ]].head(15)
)


# ============================================================
# 11. DATASET-SPECIFIC CORRELATIONS
# ============================================================

dataset_correlations = []

for dataset in DATASET_ORDER:

    subset = analysis_df.loc[
        analysis_df["dataset"].eq(dataset)
    ]

    result = correlation_analysis(
        subset,
        PIXEL_NUMERIC_FEATURES,
        scope=dataset
    )

    result["dataset"] = dataset

    dataset_correlations.append(result)

pixel_dataset_corr_df = pd.concat(
    dataset_correlations,
    ignore_index=True
)

save_analysis_table(
    pixel_dataset_corr_df,
    "017_human_pixel_correlations_by_dataset.csv"
)

print("\nTOP ASSOCIATIONS BY DATASET")

display(
    pixel_dataset_corr_df.loc[
        pixel_dataset_corr_df["status"].eq("OK")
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

# %% Original notebook cell 168
# 12. CATEGORY-SPECIFIC CORRELATIONS
# ============================================================

category_correlations = []

for category, subset in analysis_df.groupby("category"):

    result = correlation_analysis(
        subset,
        PIXEL_NUMERIC_FEATURES,
        scope=category
    )

    result["category"] = category

    category_correlations.append(result)

pixel_category_corr_df = pd.concat(
    category_correlations,
    ignore_index=True
)

save_analysis_table(
    pixel_category_corr_df,
    "018_human_pixel_correlations_by_category.csv"
)


# ============================================================
# 13. CONDITION-LEVEL CORRELATIONS
# ============================================================

condition_correlations = []

for dataset, subset in (
    pixel_condition_summary_df.groupby("dataset")
):

    result = correlation_analysis(
        subset,
        [
            f"{feature}_mean"
            for feature in CORE_PIXEL_METRICS
        ],
        scope=dataset
    )

    result["dataset"] = dataset

    condition_correlations.append(result)

pixel_condition_corr_df = pd.concat(
    condition_correlations,
    ignore_index=True
)

save_analysis_table(
    pixel_condition_corr_df,
    "019_condition_level_pixel_correlations.csv"
)


# ============================================================
# 14. PIXEL FEATURE INTERDEPENDENCE
# ============================================================

variable_features = [
    feature
    for feature in PIXEL_NUMERIC_FEATURES
    if analysis_df[feature].nunique() > 1
]

pixel_pearson_matrix = (
    analysis_df[variable_features]
    .corr(method="pearson", min_periods=3)
)

pixel_spearman_matrix = (
    analysis_df[variable_features]
    .corr(method="spearman", min_periods=3)
)

save_analysis_table(
    pixel_pearson_matrix
    .rename_axis("feature")
    .reset_index(),
    "020_pixel_pearson_matrix.csv"
)

save_analysis_table(
    pixel_spearman_matrix
    .rename_axis("feature")
    .reset_index(),
    "021_pixel_spearman_matrix.csv"
)

redundancy_records = []

for i, feature_a in enumerate(variable_features):

    for feature_b in variable_features[i + 1:]:

        pearson_value = pixel_pearson_matrix.loc[
            feature_a, feature_b
        ]

        spearman_value = pixel_spearman_matrix.loc[
            feature_a, feature_b
        ]

        if (
            abs(pearson_value) >= 0.95
            or abs(spearman_value) >= 0.95
        ):

            redundancy_records.append({
                "feature_a": feature_a,
                "feature_b": feature_b,
                "pearson_r": pearson_value,
                "spearman_rho": spearman_value
            })

pixel_redundancy_df = pd.DataFrame(
    redundancy_records,
    columns=[
        "feature_a",
        "feature_b",
        "pearson_r",
        "spearman_rho"
    ]
)

save_analysis_table(
    pixel_redundancy_df,
    "022_highly_correlated_pixel_features.csv"
)

print("\nFEATURE INTERDEPENDENCE")
print("Variable features:", len(variable_features))
print("Highly correlated pairs:", len(pixel_redundancy_df))


# ============================================================

# %% Original notebook cell 169
# 15. REFERENCE VS FINAL CONDITION COMPARISON
# ============================================================

reference_final_records = []

for dataset in DATASET_ORDER:

    subset = analysis_df.loc[
        analysis_df["dataset"].eq(dataset)
    ]

    reference = subset.loc[
        subset["pixel_condition_role"].eq("Reference")
    ]

    final = subset.loc[
        subset["pixel_condition_role"].eq("Final")
    ]

    for feature in CORE_PIXEL_METRICS:

        reference_mean = reference[feature].mean()
        final_mean = final[feature].mean()

        absolute_change = final_mean - reference_mean

        relative_change = (
            absolute_change / abs(reference_mean) * 100
            if abs(reference_mean) > 1e-10
            else np.nan
        )

        reference_final_records.append({
            "dataset": dataset,
            "feature": feature,
            "reference_condition":
                CONDITION_ORDER[dataset][0],
            "final_condition":
                CONDITION_ORDER[dataset][-1],
            "reference_images": len(reference),
            "final_images": len(final),
            "reference_mean": reference_mean,
            "final_mean": final_mean,
            "absolute_change": absolute_change,
            "relative_change_pct": relative_change,
            "reference_human_accuracy":
                reference["human_accuracy"].mean(),
            "final_human_accuracy":
                final["human_accuracy"].mean(),
            "human_accuracy_change_pp": (
                final["human_accuracy"].mean()
                - reference["human_accuracy"].mean()
            ) * 100
        })

pixel_reference_final_df = pd.DataFrame(
    reference_final_records
)

save_analysis_table(
    pixel_reference_final_df,
    "023_reference_final_pixel_comparison.csv"
)

print("\nREFERENCE VS FINAL CONDITION")

display(
    pixel_reference_final_df.loc[
        pixel_reference_final_df["feature"].eq("gray_std")
    ]
)


# ============================================================

# %% Original notebook cell 170
# 16. FINAL VALIDATION
# ============================================================

assert dimension_df["image_count"].sum() == 7360

assert channel_distribution_df[
    "image_count"
].sum() == 7360

assert pixel_condition_summary_df[
    "images"
].sum() == 7360

assert pixel_condition_summary_df[
    "human_trials"
].sum() == 29440

assert pixel_condition_summary_df[
    "correct_responses"
].sum() == 17069

assert len(pixel_quality_df) == 112

assert pixel_dataset_corr_df["dataset"].nunique() == 6

assert pixel_category_corr_df["category"].nunique() == 16

for filename in saved_tables:

    path = IP_TABLES_DIR / filename

    assert path.is_file()
    assert path.stat().st_size > 0

elapsed_seconds = time.perf_counter() - start


# ============================================================
# 17. STATISTICAL ANALYSIS READINESS
# ============================================================

pixel_statistics_readiness = {
    "pixel_statistics_ready": True,
    "images": int(len(analysis_df)),
    "total_pixel_features": len(EXPECTED_PIXEL_KEYS),
    "numeric_features": len(PIXEL_NUMERIC_FEATURES),
    "variable_numeric_features": len(variable_features),
    "constant_features": len(constant_features),
    "datasets": int(analysis_df["dataset"].nunique()),
    "categories": int(analysis_df["category"].nunique()),
    "conditions": len(pixel_condition_summary_df),
    "human_trials": int(analysis_df["human_trials"].sum()),
    "correlation_methods": ["Pearson", "Spearman"],
    "multiple_testing_correction": "Benjamini-Hochberg",
    "significance_threshold": 0.05,
    "correlation_inference": "Exploratory",
    "high_correlation_threshold": 0.95,
    "highly_correlated_feature_pairs":
        len(pixel_redundancy_df),
    "saved_tables": len(saved_tables),
    "table_names": saved_tables,
    "image_decode_required": False,
    "resize_applied": False,
    "features_removed": False,
    "elapsed_seconds": round(elapsed_seconds, 2),
    "next_phase": "Pixel feature visualization"
}

PIXEL_STATISTICS_READINESS_PATH = (
    IMAGE_PROCESSING_DIR
    / "pixel_statistics_readiness.json"
)

PIXEL_STATISTICS_READINESS_PATH.write_text(
    json.dumps(
        pixel_statistics_readiness,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


# ============================================================

# %% Original notebook cell 171
# 18. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("PIXEL STATISTICAL ANALYSIS SUMMARY")
print("=" * 65)

for key, value in pixel_statistics_readiness.items():

    if key != "table_names":
        print(f"{key:<38}: {value}")

print("\nSAVED TABLES")

for filename in saved_tables:
    print("✓", filename)

print("\n✓ Descriptive statistics completed.")
print("✓ Human-pixel correlations calculated.")
print("✓ Multiple testing correction applied.")
print("✓ Feature interdependence analyzed.")
print("✓ All original features preserved.")
print("✓ Statistical analysis validated.")

print("\nNEXT: Pixel Feature Visualization")
print("=" * 65)
