# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 193

# ============================================================
# 46 — SPATIAL FEATURE STATISTICAL ANALYSIS
# VisualLimit
# ============================================================

import json
import time
import numpy as np
import pandas as pd

from scipy.stats import ttest_ind, mannwhitneyu
from scipy.special import gammaln
from IPython.display import display

start = time.perf_counter()

# ============================================================
# 1. READINESS VALIDATION
# ============================================================

assert spatial_readiness["spatial_extraction_ready"]
assert len(spatial_features_df) == 7360
assert len(spatial_benchmark_df) == 7360

assert not spatial_benchmark_df.duplicated(IP_KEYS).any()

assert spatial_benchmark_df["human_trials"].sum() == 29440
assert spatial_benchmark_df["correct_responses"].sum() == 17069

spatial_analysis_df = spatial_benchmark_df.copy()

SPATIAL_NUMERIC_FEATURES = sorted([
    feature
    for feature in EXPECTED_SPATIAL_KEYS
    if pd.api.types.is_numeric_dtype(
        spatial_analysis_df[feature]
    )
    and not pd.api.types.is_bool_dtype(
        spatial_analysis_df[feature]
    )
])

assert len(EXPECTED_SPATIAL_KEYS) == 133
assert len(SPATIAL_NUMERIC_FEATURES) == 133

# Preserve existing table registry during repeated execution.

spatial_saved_tables = list(dict.fromkeys(
    globals().get("spatial_saved_tables", [])
))


def save_spatial_analysis_table(frame, filename):

    path = IP_TABLES_DIR / filename

    save_pixel_table(frame, path)

    assert path.is_file()
    assert path.stat().st_size > 0

    if filename not in spatial_saved_tables:
        spatial_saved_tables.append(filename)

    return path


print("=" * 70)
print("SPATIAL FEATURE STATISTICAL ANALYSIS")
print("=" * 70)

print("Images:", len(spatial_analysis_df))
print("Spatial features:", len(EXPECTED_SPATIAL_KEYS))
print("Numeric features:", len(SPATIAL_NUMERIC_FEATURES))

print(
    "Registered tables:",
    len(spatial_saved_tables)
)

print("Table registration initialized successfully.")

# ============================================================

# %% Original notebook cell 194
# 2. FEATURE FAMILY CLASSIFICATION
# ============================================================

def spatial_feature_family(feature):

    if feature in [
        "shannon_entropy",
        "normalized_entropy",
        "intensity_uniformity",
        "occupied_intensity_levels"
    ]:
        return "Intensity Information"

    if "orientation" in feature:
        return "Gradient Orientation"

    if "gradient" in feature:
        return "Gradient Magnitude"

    if "edge" in feature:
        return "Edge Structure"

    if feature.startswith((
        "laplacian",
        "tenengrad",
        "brenner"
    )):
        return "Sharpness"

    if "local_contrast" in feature:
        return "Local Contrast"

    if feature.startswith("autocorrelation"):
        return "Spatial Autocorrelation"

    if feature.startswith("glcm"):
        return "GLCM Texture"

    if feature.startswith("lbp"):
        return "LBP Texture"

    if (
        feature.startswith("structure")
        or "coherence" in feature
    ):
        return "Structure Tensor"

    return "Other"


spatial_family_df = pd.DataFrame([
    {
        "feature": feature,
        "family": spatial_feature_family(feature)
    }
    for feature in sorted(EXPECTED_SPATIAL_KEYS)
])

assert len(spatial_family_df) == 133

assert not spatial_family_df[
    "family"
].eq("Other").any()

save_spatial_analysis_table(
    spatial_family_df,
    "028_spatial_feature_families.csv"
)

print("\nSPATIAL FEATURE FAMILIES")

display(
    spatial_family_df.groupby("family")
    .size()
    .reset_index(name="feature_count")
)


# ============================================================

# %% Original notebook cell 195
# 3. FEATURE QUALITY AND VARIABILITY
# ============================================================

spatial_quality_records = []

for feature in sorted(EXPECTED_SPATIAL_KEYS):

    series = spatial_analysis_df[feature]

    spatial_quality_records.append({

        "feature": feature,

        "family":
            spatial_feature_family(feature),

        "dtype":
            str(series.dtype),

        "observations":
            len(series),

        "valid_values":
            int(series.notna().sum()),

        "missing_values":
            int(series.isna().sum()),

        "missing_pct":
            float(series.isna().mean() * 100),

        "unique_values":
            int(series.nunique()),

        "is_constant":
            bool(series.nunique() <= 1)
    })


spatial_analysis_quality_df = pd.DataFrame(
    spatial_quality_records
)

save_spatial_analysis_table(
    spatial_analysis_quality_df,
    "029_spatial_analysis_quality.csv"
)

spatial_constant_features = (
    spatial_analysis_quality_df.loc[
        spatial_analysis_quality_df["is_constant"],
        "feature"
    ].tolist()
)

spatial_variable_features = [
    feature
    for feature in SPATIAL_NUMERIC_FEATURES
    if spatial_analysis_df[feature].nunique() > 1
]

print("\nFEATURE QUALITY")

print(
    "Constant features:",
    len(spatial_constant_features)
)

print(
    "Variable features:",
    len(spatial_variable_features)
)

display(
    spatial_analysis_quality_df.head(15)
)


# ============================================================

# %% Original notebook cell 196
# 4. GLOBAL DESCRIPTIVE STATISTICS
# ============================================================

spatial_global_stats_df = pd.DataFrame([
    {
        "feature": feature,

        "family":
            spatial_feature_family(feature),

        **descriptive_statistics(
            spatial_analysis_df[feature]
        )
    }
    for feature in SPATIAL_NUMERIC_FEATURES
])

save_spatial_analysis_table(
    spatial_global_stats_df,
    "030_global_spatial_statistics.csv"
)


CORE_SPATIAL_METRICS = [

    "shannon_entropy",
    "normalized_entropy",
    "intensity_uniformity",

    "gradient_magnitude_mean",
    "gradient_energy",
    "gradient_orientation_entropy_normalized",
    "dominant_orientation_strength",

    "canny_edge_density",
    "edge_component_count",

    "laplacian_variance",
    "tenengrad",
    "brenner_combined",

    "local_contrast_mean",

    "autocorrelation_horizontal_lag1",
    "autocorrelation_vertical_lag1",

    "glcm_contrast_mean",
    "glcm_dissimilarity_mean",
    "glcm_homogeneity_mean",
    "glcm_energy_mean",
    "glcm_correlation_mean",
    "glcm_entropy_mean",

    "lbp_entropy",
    "lbp_uniform_ratio",

    "structure_coherence_mean",
    "structure_tensor_energy",
    "energy_weighted_coherence"
]

assert set(CORE_SPATIAL_METRICS).issubset(
    EXPECTED_SPATIAL_KEYS
)

print("\nGLOBAL SPATIAL STATISTICS")

display(
    spatial_global_stats_df.loc[
        spatial_global_stats_df["feature"].isin(
            CORE_SPATIAL_METRICS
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

# %% Original notebook cell 197
# 5. GROUPED DESCRIPTIVE STATISTICS
# ============================================================

def grouped_spatial_statistics(
    frame,
    group_columns
):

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

        for feature in SPATIAL_NUMERIC_FEATURES:

            records.append({

                **identifiers,

                "feature": feature,

                "family":
                    spatial_feature_family(feature),

                **descriptive_statistics(
                    group[feature]
                )
            })

    return pd.DataFrame(records)


spatial_dataset_stats_df = (
    grouped_spatial_statistics(
        spatial_analysis_df,
        ["dataset"]
    )
)

save_spatial_analysis_table(
    spatial_dataset_stats_df,
    "031_spatial_statistics_by_dataset.csv"
)


spatial_condition_stats_df = (
    grouped_spatial_statistics(
        spatial_analysis_df,
        [
            "dataset",
            "condition_normalized",
            "pixel_condition_rank"
        ]
    )
)

save_spatial_analysis_table(
    spatial_condition_stats_df,
    "032_spatial_statistics_by_condition.csv"
)


spatial_category_stats_df = (
    grouped_spatial_statistics(
        spatial_analysis_df,
        ["category"]
    )
)

save_spatial_analysis_table(
    spatial_category_stats_df,
    "033_spatial_statistics_by_category.csv"
)


spatial_dataset_category_stats_df = (
    grouped_spatial_statistics(
        spatial_analysis_df,
        ["dataset", "category"]
    )
)

save_spatial_analysis_table(
    spatial_dataset_category_stats_df,
    "034_spatial_statistics_by_dataset_category.csv"
)

print("\nGrouped spatial statistics completed.")


# ============================================================

# %% Original notebook cell 198
# 6. CONDITION-LEVEL SPATIAL CHARACTERISTICS
# ============================================================

spatial_condition_aggregations = {

    "images":
        ("image_path", "size"),

    "human_trials":
        ("human_trials", "sum"),

    "correct_responses":
        ("correct_responses", "sum")
}


for feature in SPATIAL_NUMERIC_FEATURES:

    spatial_condition_aggregations[
        f"{feature}_mean"
    ] = (feature, "mean")

    spatial_condition_aggregations[
        f"{feature}_std"
    ] = (feature, "std")


spatial_condition_summary_df = (
    spatial_analysis_df
    .groupby([
        "dataset",
        "condition_normalized",
        "pixel_condition_rank",
        "pixel_condition_role"
    ])
    .agg(**spatial_condition_aggregations)
    .reset_index()
    .sort_values([
        "dataset",
        "pixel_condition_rank"
    ])
)


spatial_condition_summary_df["human_accuracy"] = (
    spatial_condition_summary_df["correct_responses"]
    / spatial_condition_summary_df["human_trials"]
)

spatial_condition_summary_df[
    "human_accuracy_pct"
] = (
    spatial_condition_summary_df["human_accuracy"]
    * 100
)

assert len(spatial_condition_summary_df) == 41

save_spatial_analysis_table(
    spatial_condition_summary_df,
    "035_spatial_condition_human_summary.csv"
)

print("\nCONDITION-LEVEL SPATIAL CHARACTERISTICS")

display(
    spatial_condition_summary_df[[
        "dataset",
        "condition_normalized",
        "shannon_entropy_mean",
        "canny_edge_density_mean",
        "structure_coherence_mean_mean",
        "human_accuracy_pct"
    ]]
)


# ============================================================

# %% Original notebook cell 199
# 7. GLOBAL HUMAN-SPATIAL CORRELATIONS
# ============================================================

spatial_global_corr_df = correlation_analysis(
    spatial_analysis_df,
    SPATIAL_NUMERIC_FEATURES,
    scope="all_images"
)

spatial_global_corr_df["family"] = (
    spatial_global_corr_df["feature"]
    .map(spatial_feature_family)
)

save_spatial_analysis_table(
    spatial_global_corr_df,
    "036_global_human_spatial_correlations.csv"
)

print("\nGLOBAL HUMAN-SPATIAL CORRELATIONS")

display(
    spatial_global_corr_df[[
        "feature",
        "family",
        "n",
        "pearson_r",
        "spearman_rho",
        "spearman_q"
    ]].head(20)
)


# ============================================================
# 8. DATASET-SPECIFIC CORRELATIONS
# ============================================================

spatial_dataset_correlations = []

for dataset in DATASET_ORDER:

    subset = spatial_analysis_df.loc[
        spatial_analysis_df["dataset"].eq(dataset)
    ]

    result = correlation_analysis(
        subset,
        SPATIAL_NUMERIC_FEATURES,
        scope=dataset
    )

    result["dataset"] = dataset

    result["family"] = (
        result["feature"]
        .map(spatial_feature_family)
    )

    spatial_dataset_correlations.append(result)


spatial_dataset_corr_df = pd.concat(
    spatial_dataset_correlations,
    ignore_index=True
)

save_spatial_analysis_table(
    spatial_dataset_corr_df,
    "037_human_spatial_correlations_by_dataset.csv"
)

print("\nTOP SPATIAL ASSOCIATIONS BY DATASET")

display(
    spatial_dataset_corr_df.loc[
        spatial_dataset_corr_df["status"].eq("OK")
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

# %% Original notebook cell 200
# 9. CATEGORY-SPECIFIC CORRELATIONS
# ============================================================

spatial_category_correlations = []

for category, subset in (
    spatial_analysis_df.groupby("category")
):

    result = correlation_analysis(
        subset,
        SPATIAL_NUMERIC_FEATURES,
        scope=category
    )

    result["category"] = category

    result["family"] = (
        result["feature"]
        .map(spatial_feature_family)
    )

    spatial_category_correlations.append(result)


spatial_category_corr_df = pd.concat(
    spatial_category_correlations,
    ignore_index=True
)

save_spatial_analysis_table(
    spatial_category_corr_df,
    "038_human_spatial_correlations_by_category.csv"
)


# ============================================================
# 10. CONDITION-LEVEL CORRELATIONS
# ============================================================

spatial_condition_correlations = []

for dataset, subset in (
    spatial_condition_summary_df.groupby("dataset")
):

    result = correlation_analysis(
        subset,
        [
            f"{feature}_mean"
            for feature in SPATIAL_NUMERIC_FEATURES
        ],
        scope=dataset
    )

    result["dataset"] = dataset

    spatial_condition_correlations.append(result)


spatial_condition_corr_df = pd.concat(
    spatial_condition_correlations,
    ignore_index=True
)

save_spatial_analysis_table(
    spatial_condition_corr_df,
    "039_condition_level_spatial_correlations.csv"
)


# ============================================================

# %% Original notebook cell 201
# 11. SPATIAL FEATURE INTERDEPENDENCE
# ============================================================

spatial_pearson_matrix = (
    spatial_analysis_df[spatial_variable_features]
    .corr(
        method="pearson",
        min_periods=3
    )
)

spatial_spearman_matrix = (
    spatial_analysis_df[spatial_variable_features]
    .corr(
        method="spearman",
        min_periods=3
    )
)

save_spatial_analysis_table(
    spatial_pearson_matrix
    .rename_axis("feature")
    .reset_index(),
    "040_spatial_pearson_matrix.csv"
)

save_spatial_analysis_table(
    spatial_spearman_matrix
    .rename_axis("feature")
    .reset_index(),
    "041_spatial_spearman_matrix.csv"
)


spatial_redundancy_records = []

for i, feature_a in enumerate(
    spatial_variable_features
):

    for feature_b in spatial_variable_features[i + 1:]:

        pearson_value = spatial_pearson_matrix.loc[
            feature_a,
            feature_b
        ]

        spearman_value = spatial_spearman_matrix.loc[
            feature_a,
            feature_b
        ]

        if (
            abs(pearson_value) >= 0.95
            or abs(spearman_value) >= 0.95
        ):

            spatial_redundancy_records.append({

                "feature_a": feature_a,
                "feature_b": feature_b,

                "family_a":
                    spatial_feature_family(feature_a),

                "family_b":
                    spatial_feature_family(feature_b),

                "pearson_r": pearson_value,

                "spearman_rho": spearman_value
            })


spatial_redundancy_df = pd.DataFrame(
    spatial_redundancy_records,
    columns=[
        "feature_a",
        "feature_b",
        "family_a",
        "family_b",
        "pearson_r",
        "spearman_rho"
    ]
)

save_spatial_analysis_table(
    spatial_redundancy_df,
    "042_highly_correlated_spatial_features.csv"
)

print("\nSPATIAL FEATURE INTERDEPENDENCE")

print(
    "Highly correlated pairs:",
    len(spatial_redundancy_df)
)


# ============================================================

# %% Original notebook cell 202
# 12. REFERENCE VS FINAL CONDITION COMPARISON
# ============================================================

spatial_reference_final_records = []

for dataset in DATASET_ORDER:

    subset = spatial_analysis_df.loc[
        spatial_analysis_df["dataset"].eq(dataset)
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

    for feature in SPATIAL_NUMERIC_FEATURES:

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

        spatial_reference_final_records.append({

            "dataset": dataset,
            "feature": feature,

            "family":
                spatial_feature_family(feature),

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
                reference_accuracy,

            "final_human_accuracy":
                final_accuracy,

            "human_accuracy_change_pp":
                (final_accuracy - reference_accuracy)
                * 100
        })


spatial_reference_final_df = pd.DataFrame(
    spatial_reference_final_records
)

save_spatial_analysis_table(
    spatial_reference_final_df,
    "043_reference_final_spatial_comparison.csv"
)

print("\nREFERENCE VS FINAL CONDITION")

display(
    spatial_reference_final_df.loc[
        spatial_reference_final_df["feature"].isin([
            "shannon_entropy",
            "canny_edge_density",
            "structure_coherence_mean"
        ]),
        [
            "dataset",
            "feature",
            "reference_mean",
            "final_mean",
            "relative_change_pct",
            "human_accuracy_change_pp"
        ]
    ]
)


# ============================================================

# %% Original notebook cell 203
# ============================================================
# 13. CATEGORY-CONTROLLED CONDITION COMPARISON
# ============================================================

# Reference and final conditions contain different
# source images. Comparisons are performed within
# the same dataset and object category.
# No artificial image pairing is performed.

from scipy.stats import t as student_t
from scipy.stats import ttest_ind
from tqdm.auto import tqdm

spatial_category_comparison_records = []
spatial_source_validation_records = []


# ------------------------------------------------------------
# 13.1 NUMERICALLY STABLE WELCH TEST
# ------------------------------------------------------------

def safe_welch_test(final, reference):

    final = np.asarray(final, dtype=float)
    reference = np.asarray(reference, dtype=float)

    final = final[np.isfinite(final)]
    reference = reference[np.isfinite(reference)]

    n1, n2 = len(final), len(reference)

    if min(n1, n2) < 2:
        return np.nan, np.nan, "INSUFFICIENT_DATA"

    # Common centering for numerical stability
    origin = reference[0]

    x = final - origin
    y = reference - origin

    scale = max(
        np.abs(x).max(),
        np.abs(y).max()
    )

    if scale == 0:
        return np.nan, np.nan, "ZERO_VARIANCE"

    x = x / scale
    y = y / scale

    v1 = x.var(ddof=1) / n1
    v2 = y.var(ddof=1) / n2

    se2 = v1 + v2

    if se2 <= 0:
        return np.nan, np.nan, "ZERO_VARIANCE"

    t_stat = (
        x.mean() - y.mean()
    ) / np.sqrt(se2)

    # Welch-Satterthwaite degrees of freedom
    df = 1 / (
        (v1 / se2)**2 / (n1 - 1)
        + (v2 / se2)**2 / (n2 - 1)
    )

    p_value = 2 * student_t.sf(
        abs(t_stat), df
    )

    if (
        not np.isfinite(t_stat)
        or not np.isfinite(p_value)
    ):
        return np.nan, np.nan, "UNDEFINED"

    return float(t_stat), float(p_value), "OK"


# ------------------------------------------------------------
# 13.2 WELCH SYNTHETIC VERIFICATION
# ------------------------------------------------------------

_test_x = np.array([1., 2., 4., 8.])
_test_y = np.array([2., 3., 5., 6., 9.])

_expected = ttest_ind(
    _test_x,
    _test_y,
    equal_var=False
)

_actual = safe_welch_test(
    _test_x,
    _test_y
)

# Agreement with SciPy
assert _actual[2] == "OK"

assert np.allclose(
    _actual[:2],
    [_expected.statistic, _expected.pvalue]
)

# Both groups have zero variance
assert safe_welch_test(
    [1., 1.],
    [2., 2.]
)[2] == "ZERO_VARIANCE"

# Insufficient observations
assert safe_welch_test(
    [1.],
    [2., 3.]
)[2] == "INSUFFICIENT_DATA"

# One group has zero variance
assert safe_welch_test(
    [1., 1., 1.],
    [1., 2., 3.]
)[2] == "OK"

# Large numerical offset
assert np.allclose(
    safe_welch_test(
        _test_x + 1e12,
        _test_y + 1e12
    )[:2],
    _actual[:2]
)

print("Welch synthetic verification: PASSED")


# ------------------------------------------------------------
# 13.3 HEDGES' G EFFECT SIZE
# ------------------------------------------------------------

def hedges_g_independent(reference, final):

    reference = np.asarray(
        reference, dtype=float
    )

    final = np.asarray(
        final, dtype=float
    )

    n_ref = len(reference)
    n_final = len(final)

    if n_ref < 2 or n_final < 2:
        return np.nan

    df = n_ref + n_final - 2

    pooled_variance = (
        (n_ref - 1) * reference.var(ddof=1)
        + (n_final - 1) * final.var(ddof=1)
    ) / df

    if pooled_variance <= 0:
        return np.nan

    pooled_std = np.sqrt(pooled_variance)

    cohens_d = (
        final.mean() - reference.mean()
    ) / pooled_std

    correction = np.exp(
        gammaln(df / 2)
        - 0.5 * np.log(df / 2)
        - gammaln((df - 1) / 2)
    )

    return float(correction * cohens_d)


# ------------------------------------------------------------
# 13.4 BENJAMINI-HOCHBERG CORRECTION
# ------------------------------------------------------------

def spatial_bh_adjust(p_values):

    p_values = np.asarray(
        p_values, dtype=float
    )

    adjusted = np.full(
        p_values.shape, np.nan
    )

    valid = np.isfinite(p_values)

    p = p_values[valid]

    if len(p) == 0:
        return adjusted

    order = np.argsort(p)
    sorted_p = p[order]

    ranks = np.arange(
        1, len(p) + 1
    )

    q = sorted_p * len(p) / ranks

    q = np.minimum.accumulate(
        q[::-1]
    )[::-1]

    q = np.clip(q, 0, 1)

    restored = np.empty_like(q)
    restored[order] = q

    adjusted[valid] = restored

    return adjusted


# ------------------------------------------------------------
# 13.5 EFFECT SIZE CLASSIFICATION
# ------------------------------------------------------------

def classify_hedges_g(value):

    if not np.isfinite(value):
        return "Undefined"

    magnitude = abs(value)

    if magnitude < 0.2:
        return "Negligible"

    if magnitude < 0.5:
        return "Small"

    if magnitude < 0.8:
        return "Medium"

    return "Large"


# ------------------------------------------------------------
# 13.6 SOURCE IMAGE VALIDATION
# ------------------------------------------------------------

for dataset in DATASET_ORDER:

    subset = spatial_analysis_df.loc[
        spatial_analysis_df["dataset"].eq(dataset)
    ]

    reference = subset.loc[
        subset["pixel_condition_role"].eq("Reference")
    ]

    final = subset.loc[
        subset["pixel_condition_role"].eq("Final")
    ]

    assert not reference.empty
    assert not final.empty

    assert subset["source_id"].notna().all()

    assert subset["source_id"].is_unique, (
        f"Repeated source IDs: {dataset}"
    )

    reference_ids = set(reference["source_id"])
    final_ids = set(final["source_id"])

    shared_sources = reference_ids & final_ids

    assert len(shared_sources) == 0, (
        f"Overlapping source IDs: {dataset}"
    )

    spatial_source_validation_records.append({

        "dataset": dataset,

        "total_images": len(subset),

        "unique_source_ids":
            subset["source_id"].nunique(),

        "reference_images": len(reference),

        "final_images": len(final),

        "shared_source_ids": len(shared_sources),

        "source_groups_disjoint":
            len(shared_sources) == 0
    })


spatial_source_validation_df = pd.DataFrame(
    spatial_source_validation_records
)

print("\nSOURCE IMAGE VALIDATION")

display(spatial_source_validation_df)


# ------------------------------------------------------------
# 13.7 CATEGORY-CONTROLLED COMPARISONS
# ------------------------------------------------------------

for dataset in tqdm(
    DATASET_ORDER,
    desc="Category-controlled comparisons"
):

    subset = spatial_analysis_df.loc[
        spatial_analysis_df["dataset"].eq(dataset)
    ]

    for category in sorted(
        subset["category"].unique()
    ):

        category_subset = subset.loc[
            subset["category"].eq(category)
        ]

        reference = category_subset.loc[
            category_subset[
                "pixel_condition_role"
            ].eq("Reference")
        ]

        final = category_subset.loc[
            category_subset[
                "pixel_condition_role"
            ].eq("Final")
        ]

        assert not reference.empty, (
            f"No reference: {dataset}, {category}"
        )

        assert not final.empty, (
            f"No final: {dataset}, {category}"
        )

        # Human recognition performance

        reference_trials = int(
            reference["human_trials"].sum()
        )

        final_trials = int(
            final["human_trials"].sum()
        )

        reference_correct = int(
            reference["correct_responses"].sum()
        )

        final_correct = int(
            final["correct_responses"].sum()
        )

        reference_accuracy = (
            reference_correct / reference_trials
        )

        final_accuracy = (
            final_correct / final_trials
        )

        accuracy_change_pp = (
            final_accuracy - reference_accuracy
        ) * 100

        for feature in SPATIAL_NUMERIC_FEATURES:

            ref_values = (
                reference[feature]
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
                .to_numpy(dtype=float)
            )

            final_values = (
                final[feature]
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
                .to_numpy(dtype=float)
            )

            n_ref = len(ref_values)
            n_final = len(final_values)

            # Descriptive statistics

            reference_mean = (
                float(ref_values.mean())
                if n_ref else np.nan
            )

            final_mean = (
                float(final_values.mean())
                if n_final else np.nan
            )

            reference_std = (
                float(ref_values.std(ddof=1))
                if n_ref > 1 else np.nan
            )

            final_std = (
                float(final_values.std(ddof=1))
                if n_final > 1 else np.nan
            )

            reference_median = (
                float(np.median(ref_values))
                if n_ref else np.nan
            )

            final_median = (
                float(np.median(final_values))
                if n_final else np.nan
            )

            absolute_change = (
                final_mean - reference_mean
            )

            relative_change = (
                absolute_change
                / abs(reference_mean) * 100
                if np.isfinite(reference_mean)
                and abs(reference_mean) > 1e-10
                else np.nan
            )

            # Initialize statistical results

            welch_t = np.nan
            welch_p = np.nan

            mannwhitney_u = np.nan
            mannwhitney_p = np.nan

            effect_size = np.nan
            rank_biserial = np.nan

            status = "INSUFFICIENT_DATA"
            welch_status = "INSUFFICIENT_DATA"
            mannwhitney_status = "INSUFFICIENT_DATA"

            if n_ref >= 2 and n_final >= 2:

                status = "OK"

                # Numerically stable Welch test

                welch_t, welch_p, welch_status = (
                    safe_welch_test(
                        final_values,
                        ref_values
                    )
                )

                # Mann-Whitney U test

                mannwhitney_result = mannwhitneyu(
                    final_values,
                    ref_values,
                    alternative="two-sided",
                    method="auto"
                )

                mannwhitney_u = float(
                    mannwhitney_result.statistic
                )

                mannwhitney_p = float(
                    mannwhitney_result.pvalue
                )

                mannwhitney_status = (
                    "OK"
                    if np.isfinite(mannwhitney_p)
                    else "UNDEFINED"
                )

                # Standardized mean difference

                effect_size = hedges_g_independent(
                    ref_values,
                    final_values
                )

                # Rank-biserial effect size

                rank_biserial = (
                    2 * mannwhitney_u
                    / (n_ref * n_final)
                    - 1
                )

            # Store comparison results

            spatial_category_comparison_records.append({

                "dataset": dataset,

                "category": category,

                "feature": feature,

                "family":
                    spatial_feature_family(feature),

                "reference_condition":
                    CONDITION_ORDER[dataset][0],

                "final_condition":
                    CONDITION_ORDER[dataset][-1],

                "reference_images": len(reference),

                "final_images": len(final),

                "reference_valid_values": n_ref,

                "final_valid_values": n_final,

                "reference_mean": reference_mean,

                "final_mean": final_mean,

                "reference_std": reference_std,

                "final_std": final_std,

                "reference_median": reference_median,

                "final_median": final_median,

                "absolute_change": absolute_change,

                "relative_change_pct": relative_change,

                "welch_t": welch_t,

                "welch_p": welch_p,

                "welch_status": welch_status,

                "mannwhitney_u": mannwhitney_u,

                "mannwhitney_p": mannwhitney_p,

                "mannwhitney_status":
                    mannwhitney_status,

                "hedges_g": effect_size,

                "rank_biserial": rank_biserial,

                "reference_human_trials":
                    reference_trials,

                "final_human_trials":
                    final_trials,

                "reference_correct_responses":
                    reference_correct,

                "final_correct_responses":
                    final_correct,

                "reference_human_accuracy":
                    reference_accuracy,

                "final_human_accuracy":
                    final_accuracy,

                "human_accuracy_change_pp":
                    accuracy_change_pp,

                "status": status
            })


spatial_category_comparison_df = pd.DataFrame(
    spatial_category_comparison_records
)


# ------------------------------------------------------------
# 13.8 MULTIPLE TESTING CORRECTION
# ------------------------------------------------------------

spatial_category_comparison_df["welch_q"] = (
    spatial_bh_adjust(
        spatial_category_comparison_df["welch_p"]
    )
)

spatial_category_comparison_df["mannwhitney_q"] = (
    spatial_bh_adjust(
        spatial_category_comparison_df["mannwhitney_p"]
    )
)

spatial_category_comparison_df[
    "welch_significant_fdr"
] = (
    spatial_category_comparison_df["welch_q"]
    .lt(0.05)
)

spatial_category_comparison_df[
    "mannwhitney_significant_fdr"
] = (
    spatial_category_comparison_df["mannwhitney_q"]
    .lt(0.05)
)

spatial_category_comparison_df[
    "effect_size_class"
] = (
    spatial_category_comparison_df["hedges_g"]
    .map(classify_hedges_g)
)

spatial_category_comparison_df[
    "abs_hedges_g"
] = (
    spatial_category_comparison_df["hedges_g"]
    .abs()
)


# ------------------------------------------------------------
# 13.9 CATEGORY COMPARISON VALIDATION
# ------------------------------------------------------------

expected_category_comparisons = (
    6 * 16 * len(SPATIAL_NUMERIC_FEATURES)
)

assert len(
    spatial_category_comparison_df
) == expected_category_comparisons

assert not spatial_category_comparison_df.duplicated(
    ["dataset", "category", "feature"]
).any()

assert spatial_category_comparison_df[
    "dataset"
].nunique() == 6

assert spatial_category_comparison_df[
    "category"
].nunique() == 16

assert spatial_category_comparison_df[
    "feature"
].nunique() == 133

assert spatial_source_validation_df[
    "shared_source_ids"
].eq(0).all()

assert spatial_source_validation_df[
    "source_groups_disjoint"
].all()

assert spatial_category_comparison_df[
    "status"
].eq("OK").all()

# Validate probability ranges

for column in [
    "welch_p",
    "welch_q",
    "mannwhitney_p",
    "mannwhitney_q"
]:

    assert spatial_category_comparison_df[
        column
    ].dropna().between(0, 1).all()

# Validate effect size range

assert spatial_category_comparison_df[
    "rank_biserial"
].dropna().between(
    -1.000001, 1.000001
).all()

# Validate observation counts

assert (
    spatial_category_comparison_df[
        "reference_valid_values"
    ]
    <= spatial_category_comparison_df[
        "reference_images"
    ]
).all()

assert (
    spatial_category_comparison_df[
        "final_valid_values"
    ]
    <= spatial_category_comparison_df[
        "final_images"
    ]
).all()


# ------------------------------------------------------------
# 13.10 SAVE CATEGORY-CONTROLLED RESULTS
# ------------------------------------------------------------

save_spatial_analysis_table(
    spatial_category_comparison_df,
    "044_category_controlled_spatial_comparison.csv"
)


# ------------------------------------------------------------
# 13.11 CATEGORY EFFECT SUMMARY
# ------------------------------------------------------------

spatial_category_effect_summary_df = (
    spatial_category_comparison_df
    .groupby(["dataset", "family"])
    .agg(

        comparisons=(
            "feature", "size"
        ),

        valid_hedges_g=(
            "hedges_g", "count"
        ),

        median_abs_hedges_g=(
            "abs_hedges_g", "median"
        ),

        mean_abs_hedges_g=(
            "abs_hedges_g", "mean"
        ),

        significant_welch_tests=(
            "welch_significant_fdr", "sum"
        ),

        significant_mannwhitney_tests=(
            "mannwhitney_significant_fdr", "sum"
        )
    )
    .reset_index()
)


# ------------------------------------------------------------
# 13.12 FINAL RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("CATEGORY-CONTROLLED COMPARISON")
print("=" * 60)

print(
    "Total comparisons:",
    len(spatial_category_comparison_df)
)

print(
    "Shared source IDs:",
    spatial_source_validation_df[
        "shared_source_ids"
    ].sum()
)

print(
    "Valid Welch tests:",
    spatial_category_comparison_df[
        "welch_status"
    ].eq("OK").sum()
)

print(
    "Valid Mann-Whitney tests:",
    spatial_category_comparison_df[
        "mannwhitney_status"
    ].eq("OK").sum()
)

print(
    "Significant Welch tests after FDR:",
    spatial_category_comparison_df[
        "welch_significant_fdr"
    ].sum()
)

print(
    "Significant Mann-Whitney tests after FDR:",
    spatial_category_comparison_df[
        "mannwhitney_significant_fdr"
    ].sum()
)

print(
    "Undefined Hedges g:",
    spatial_category_comparison_df[
        "hedges_g"
    ].isna().sum()
)

print("\nWELCH TEST STATUS")

display(
    spatial_category_comparison_df[
        "welch_status"
    ].value_counts()
)

print("\nTOP CATEGORY-CONTROLLED EFFECTS")

display(
    spatial_category_comparison_df
    .sort_values(
        "abs_hedges_g",
        ascending=False
    )[[
        "dataset",
        "category",
        "feature",
        "reference_mean",
        "final_mean",
        "hedges_g",
        "rank_biserial",
        "mannwhitney_q",
        "human_accuracy_change_pp"
    ]].head(20)
)

print("\nCATEGORY EFFECT SUMMARY")

display(spatial_category_effect_summary_df)

print("\nCategory-controlled comparisons completed.")

# %% Original notebook cell 204
# 14. PIXEL VS SPATIAL FEATURE ASSOCIATIONS
# ============================================================

combined_numeric_features = sorted(
    set(PIXEL_NUMERIC_FEATURES)
    | set(SPATIAL_NUMERIC_FEATURES)
)

combined_human_corr_df = correlation_analysis(
    spatial_analysis_df,
    combined_numeric_features,
    scope="combined_features"
)

combined_human_corr_df["feature_type"] = (
    combined_human_corr_df["feature"].map(
        lambda feature:
            "Spatial"
            if feature in EXPECTED_SPATIAL_KEYS
            else "Pixel"
    )
)

combined_human_corr_df["family"] = (
    combined_human_corr_df.apply(
        lambda row:
            spatial_feature_family(row["feature"])
            if row["feature_type"] == "Spatial"
            else "Pixel Statistics",
        axis=1
    )
)

save_spatial_analysis_table(
    combined_human_corr_df,
    "045_combined_pixel_spatial_correlations.csv"
)


feature_type_comparison_df = (
    combined_human_corr_df.loc[
        combined_human_corr_df["status"].eq("OK")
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

save_spatial_analysis_table(
    feature_type_comparison_df,
    "046_pixel_spatial_association_comparison.csv"
)

print("\nPIXEL VS SPATIAL ASSOCIATIONS")

display(
    feature_type_comparison_df
)

display(
    combined_human_corr_df[[
        "feature",
        "feature_type",
        "family",
        "pearson_r",
        "spearman_rho",
        "spearman_q"
    ]].head(20)
)


# ============================================================

# %% Original notebook cell 205
# 15. FEATURE FAMILY ASSOCIATION SUMMARY
# ============================================================

spatial_family_summary_df = (
    spatial_global_corr_df.loc[
        spatial_global_corr_df["status"].eq("OK")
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

save_spatial_analysis_table(
    spatial_family_summary_df,
    "047_spatial_family_association_summary.csv"
)

print("\nFEATURE FAMILY ASSOCIATIONS")

display(
    spatial_family_summary_df
)


# ============================================================
# 16. FINAL VALIDATION
# ============================================================

assert len(
    spatial_analysis_quality_df
) == 133

assert len(
    spatial_condition_summary_df
) == 41

assert spatial_condition_summary_df[
    "images"
].sum() == 7360

assert spatial_condition_summary_df[
    "human_trials"
].sum() == 29440

assert spatial_condition_summary_df[
    "correct_responses"
].sum() == 17069

assert spatial_dataset_corr_df[
    "dataset"
].nunique() == 6

assert spatial_category_corr_df[
    "category"
].nunique() == 16

assert len(
    EXPECTED_PIXEL_KEYS
    | EXPECTED_SPATIAL_KEYS
) == 245

assert (
    EXPECTED_PIXEL_KEYS
    | EXPECTED_SPATIAL_KEYS
).issubset(
    spatial_analysis_df.columns
)

assert len(
    spatial_category_comparison_df
) == 12768

assert len(
    spatial_source_validation_df
) == 6

assert spatial_source_validation_df[
    "total_images"
].sum() == 7360

assert spatial_source_validation_df[
    "source_groups_disjoint"
].all()

assert spatial_category_comparison_df[
    "status"
].eq("OK").all()

assert len(spatial_saved_tables) == 20

assert len(
    set(spatial_saved_tables)
) == 20

for filename in spatial_saved_tables:

    path = IP_TABLES_DIR / filename

    assert path.is_file(), filename

    assert path.stat().st_size > 0, filename


# ============================================================

# %% Original notebook cell 206
# 17. REMOVE OBSOLETE INVALID COMPARISON OUTPUT
# ============================================================

obsolete_paired_path = (
    IP_TABLES_DIR
    / "044_matched_source_spatial_comparison.csv"
)

if obsolete_paired_path.is_file():

    obsolete_paired_path.unlink()

    print(
        "\nObsolete matched-source table removed."
    )

if "spatial_paired_df" in globals():

    del spatial_paired_df

if "spatial_paired_records" in globals():

    del spatial_paired_records


# ============================================================
# 18. STATISTICAL ANALYSIS READINESS
# ============================================================

elapsed_seconds = (
    time.perf_counter() - start
)

spatial_statistics_readiness = {

    "spatial_statistics_ready":
        True,

    "images":
        int(len(spatial_analysis_df)),

    "spatial_features":
        len(EXPECTED_SPATIAL_KEYS),

    "numeric_spatial_features":
        len(SPATIAL_NUMERIC_FEATURES),

    "variable_spatial_features":
        len(spatial_variable_features),

    "constant_spatial_features":
        len(spatial_constant_features),

    "spatial_feature_families":
        int(
            spatial_family_df[
                "family"
            ].nunique()
        ),

    "pixel_features_preserved":
        len(EXPECTED_PIXEL_KEYS),

    "combined_feature_count":
        len(
            EXPECTED_PIXEL_KEYS
            | EXPECTED_SPATIAL_KEYS
        ),

    "datasets":
        int(
            spatial_analysis_df[
                "dataset"
            ].nunique()
        ),

    "categories":
        int(
            spatial_analysis_df[
                "category"
            ].nunique()
        ),

    "conditions":
        len(spatial_condition_summary_df),

    "human_trials":
        int(
            spatial_analysis_df[
                "human_trials"
            ].sum()
        ),

    "correct_responses":
        int(
            spatial_analysis_df[
                "correct_responses"
            ].sum()
        ),

    "correlation_methods": [
        "Pearson",
        "Spearman"
    ],

    "multiple_testing_correction":
        "Benjamini-Hochberg",

    "correlation_inference":
        "Exploratory",

    "matched_source_comparison":
        False,

    "matched_source_comparison_applicable":
        False,

    "category_controlled_comparison":
        True,

    "source_groups_disjoint_within_dataset":
        bool(
            spatial_source_validation_df[
                "source_groups_disjoint"
            ].all()
        ),

    "shared_source_ids_within_dataset":
        int(
            spatial_source_validation_df[
                "shared_source_ids"
            ].sum()
        ),

    "category_comparisons":
        int(
            len(spatial_category_comparison_df)
        ),

    "independent_sample_tests": [
        "Welch t-test",
        "Mann-Whitney U"
    ],

    "effect_size_methods": [
        "Hedges g",
        "Rank-biserial correlation"
    ],

    "valid_welch_tests":
        int(
            spatial_category_comparison_df[
                "welch_status"
            ].eq("OK").sum()
        ),

    "valid_mannwhitney_tests":
        int(
            spatial_category_comparison_df[
                "mannwhitney_status"
            ].eq("OK").sum()
        ),

    "significant_welch_tests_fdr":
        int(
            spatial_category_comparison_df[
                "welch_significant_fdr"
            ].sum()
        ),

    "significant_mannwhitney_tests_fdr":
        int(
            spatial_category_comparison_df[
                "mannwhitney_significant_fdr"
            ].sum()
        ),

    "undefined_hedges_g":
        int(
            spatial_category_comparison_df[
                "hedges_g"
            ].isna().sum()
        ),

    "category_comparison_fdr_scope":
        "Global across comparisons, separately per test",

    "category_comparison_inference":
        "Exploratory",

    "statistical_independence_proven":
        False,

    "pixel_spatial_comparison":
        True,

    "predictive_performance_evaluated":
        False,

    "highly_correlated_spatial_pairs":
        len(spatial_redundancy_df),

    "saved_tables":
        len(spatial_saved_tables),

    "table_names":
        spatial_saved_tables,

    "features_removed":
        False,

    "image_decode_required":
        False,

    "resize_applied":
        False,

    "elapsed_seconds":
        round(elapsed_seconds, 2),

    "next_phase":
        "Spatial feature visualization"
}


SPATIAL_STATISTICS_READINESS_PATH = (
    IMAGE_PROCESSING_DIR
    / "spatial_statistics_readiness.json"
)

SPATIAL_STATISTICS_READINESS_PATH.write_text(
    json.dumps(
        spatial_statistics_readiness,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


# ============================================================

# %% Original notebook cell 207
# 19. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("SPATIAL STATISTICAL ANALYSIS SUMMARY")
print("=" * 70)

for key, value in spatial_statistics_readiness.items():

    if key != "table_names":

        print(f"{key:<45}: {value}")


print("\nSAVED TABLES")

for filename in spatial_saved_tables:

    print("✓", filename)


print("\n✓ Spatial descriptive statistics completed.")

print("✓ Human-spatial correlations calculated.")

print("✓ Multiple testing correction applied.")

print("✓ Source ID groups validated.")

print("✓ Category-controlled comparisons completed.")

print("✓ Welch and Mann-Whitney tests calculated.")

print("✓ Effect sizes calculated.")

print("✓ Category-level FDR correction applied.")

print("✓ Pixel and spatial associations compared.")

print("✓ All 245 features preserved.")

print("✓ No images reprocessed.")

print("\nNEXT: Spatial Feature Visualization")

print("=" * 70)
