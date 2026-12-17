# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 209

# ============================================================
# 47 — SPATIAL FEATURE VISUALIZATION
# VisualLimit
# ============================================================

import json
import time
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from IPython.display import display

start = time.perf_counter()

# ============================================================
# 1. READINESS VALIDATION
# ============================================================

assert spatial_statistics_readiness[
    "spatial_statistics_ready"
]

assert spatial_statistics_readiness[
    "category_controlled_comparison"
]

assert len(spatial_analysis_df) == 7360
assert len(EXPECTED_SPATIAL_KEYS) == 133
assert len(spatial_category_comparison_df) == 12768
assert len(spatial_condition_summary_df) == 41

assert spatial_analysis_df["human_trials"].sum() == 29440

# Preserve existing figure registry during repeated execution.

spatial_saved_figures = list(dict.fromkeys(
    globals().get("spatial_saved_figures", [])
))

sns.set_theme(
    style="whitegrid",
    context="notebook"
)

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none"
})

SPATIAL_COLORS = dict(zip(
    DATASET_ORDER,
    sns.color_palette("colorblind", 6)
))

spatial_plot_df = spatial_analysis_df.copy()

spatial_plot_df["dataset"] = pd.Categorical(
    spatial_plot_df["dataset"],
    categories=DATASET_ORDER,
    ordered=True
)


def readable_feature(feature):

    return (
        str(feature)
        .replace("_", " ")
        .replace("glcm", "GLCM")
        .replace("lbp", "LBP")
        .replace("canny", "Canny")
    )


def save_spatial_figure(fig, filename):

    fig.tight_layout()

    for extension in ["png", "svg"]:

        path = (
            IP_FIGURES_DIR
            / f"{filename}.{extension}"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

        assert path.is_file()
        assert path.stat().st_size > 0

    if filename not in spatial_saved_figures:
        spatial_saved_figures.append(filename)

    plt.show()
    plt.close(fig)


print("=" * 70)
print("SPATIAL FEATURE VISUALIZATION")
print("=" * 70)

print(
    "Registered figures:",
    len(spatial_saved_figures)
)

print("Figure registration initialized successfully.")

# ============================================================

# %% Original notebook cell 210
# 2. FEATURE FAMILY DISTRIBUTION
# ============================================================

family_counts = (
    spatial_family_df
    .groupby("family")
    .size()
    .sort_values()
)

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.barh(
    family_counts.index,
    family_counts.values,
    color=sns.color_palette(
        "viridis",
        len(family_counts)
    )
)

ax.bar_label(bars, padding=4)

ax.set_title(
    "Distribution of Spatial Feature Families",
    fontweight="bold"
)

ax.set_xlabel("Number of features")
ax.set_ylabel("Feature family")

ax.set_xlim(
    0,
    family_counts.max() * 1.15
)

save_spatial_figure(
    fig,
    "017_spatial_feature_families"
)


# ============================================================
# 3. GLOBAL SPATIAL FEATURE DISTRIBUTIONS
# ============================================================

distribution_features = [

    "shannon_entropy",
    "gradient_magnitude_mean",
    "canny_edge_density",
    "laplacian_variance",
    "local_contrast_mean",
    "glcm_contrast_mean",
    "lbp_entropy",
    "structure_coherence_mean"
]

fig, axes = plt.subplots(
    2, 4,
    figsize=(19, 9)
)

for ax, feature in zip(
    axes.flat,
    distribution_features
):

    sns.histplot(
        data=spatial_plot_df,
        x=feature,
        bins=40,
        color="#3973AC",
        ax=ax
    )

    median = spatial_plot_df[feature].median()

    ax.axvline(
        median,
        color="#D55E00",
        linestyle="--",
        linewidth=1.5,
        label=f"Median: {median:.3f}"
    )

    ax.set_title(
        readable_feature(feature)
    )

    ax.set_xlabel("Feature value")
    ax.set_ylabel("Images")
    ax.legend(fontsize=8)

fig.suptitle(
    "Global Spatial Feature Distributions",
    fontsize=17,
    fontweight="bold"
)

save_spatial_figure(
    fig,
    "018_global_spatial_distributions"
)


# ============================================================

# %% Original notebook cell 211
# 4. ENTROPY AND INTENSITY INFORMATION
# ============================================================

entropy_features = [

    "shannon_entropy",
    "normalized_entropy",
    "intensity_uniformity",
    "occupied_intensity_levels"
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, feature in zip(
    axes.flat,
    entropy_features
):

    sns.boxplot(
        data=spatial_plot_df,
        x="dataset",
        y=feature,
        hue="dataset",
        palette=SPATIAL_COLORS,
        legend=False,
        showfliers=False,
        ax=ax
    )

    ax.set_title(
        readable_feature(feature)
    )

    ax.set_xlabel("")
    ax.set_ylabel("Feature value")

    ax.tick_params(
        axis="x",
        rotation=30
    )

fig.suptitle(
    "Intensity Information Across Datasets",
    fontsize=17,
    fontweight="bold"
)

save_spatial_figure(
    fig,
    "019_entropy_intensity_comparison"
)


# ============================================================
# 5. GRADIENT AND EDGE STRUCTURE
# ============================================================

edge_features = [

    "gradient_magnitude_mean",
    "gradient_energy",
    "canny_edge_density",
    "edge_component_count"
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, feature in zip(
    axes.flat,
    edge_features
):

    sns.boxplot(
        data=spatial_plot_df,
        x="dataset",
        y=feature,
        hue="dataset",
        palette=SPATIAL_COLORS,
        legend=False,
        showfliers=False,
        ax=ax
    )

    ax.set_title(
        readable_feature(feature)
    )

    ax.set_xlabel("")
    ax.set_ylabel("Feature value")

    ax.tick_params(
        axis="x",
        rotation=30
    )

fig.suptitle(
    "Gradient and Edge Characteristics",
    fontsize=17,
    fontweight="bold"
)

save_spatial_figure(
    fig,
    "020_gradient_edge_comparison"
)


# ============================================================

# %% Original notebook cell 212
# 6. SHARPNESS AND LOCAL CONTRAST
# ============================================================

sharpness_features = [

    "laplacian_variance",
    "tenengrad",
    "local_contrast_mean",
    "local_contrast_std"
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, feature in zip(
    axes.flat,
    sharpness_features
):

    sns.boxplot(
        data=spatial_plot_df,
        x="dataset",
        y=feature,
        hue="dataset",
        palette=SPATIAL_COLORS,
        legend=False,
        showfliers=False,
        ax=ax
    )

    ax.set_title(
        readable_feature(feature)
    )

    ax.set_xlabel("")
    ax.set_ylabel("Feature value")

    ax.tick_params(
        axis="x",
        rotation=30
    )

fig.suptitle(
    "Sharpness and Local Contrast",
    fontsize=17,
    fontweight="bold"
)

save_spatial_figure(
    fig,
    "021_sharpness_local_contrast"
)


# ============================================================
# 7. GLCM TEXTURE CHARACTERISTICS
# ============================================================

glcm_plot_features = [

    "glcm_contrast_mean",
    "glcm_dissimilarity_mean",
    "glcm_homogeneity_mean",
    "glcm_energy_mean",
    "glcm_correlation_mean",
    "glcm_entropy_mean"
]

fig, axes = plt.subplots(
    2, 3,
    figsize=(19, 10)
)

for ax, feature in zip(
    axes.flat,
    glcm_plot_features
):

    sns.boxplot(
        data=spatial_plot_df,
        x="dataset",
        y=feature,
        hue="dataset",
        palette=SPATIAL_COLORS,
        legend=False,
        showfliers=False,
        ax=ax
    )

    ax.set_title(
        readable_feature(feature)
    )

    ax.set_xlabel("")
    ax.set_ylabel("Feature value")

    ax.tick_params(
        axis="x",
        rotation=35
    )

fig.suptitle(
    "GLCM Texture Characteristics",
    fontsize=17,
    fontweight="bold"
)

save_spatial_figure(
    fig,
    "022_glcm_texture_comparison"
)


# ============================================================

# %% Original notebook cell 213
# 8. LBP TEXTURE DISTRIBUTION
# ============================================================

lbp_features = [
    f"lbp_bin_{i}"
    for i in range(10)
]

assert set(lbp_features).issubset(
    spatial_plot_df.columns
)

lbp_summary = (
    spatial_plot_df
    .groupby("dataset", observed=True)[lbp_features]
    .mean()
    .reindex(DATASET_ORDER)
)

fig, ax = plt.subplots(figsize=(13, 6))

sns.heatmap(
    lbp_summary,
    annot=True,
    fmt=".3f",
    cmap="YlGnBu",
    linewidths=0.4,
    ax=ax,
    cbar_kws={
        "label": "Mean normalized frequency"
    }
)

ax.set_title(
    "Local Binary Pattern Distribution",
    fontweight="bold"
)

ax.set_xlabel("LBP histogram bin")
ax.set_ylabel("Dataset")

ax.set_xticklabels(
    range(10),
    rotation=0
)

save_spatial_figure(
    fig,
    "023_lbp_texture_distribution"
)


# ============================================================
# 9. STRUCTURAL COHERENCE
# ============================================================

coherence_features = [

    "structure_coherence_mean",
    "structure_tensor_energy",
    "energy_weighted_coherence",
    "dominant_orientation_strength"
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, feature in zip(
    axes.flat,
    coherence_features
):

    sns.boxplot(
        data=spatial_plot_df,
        x="dataset",
        y=feature,
        hue="dataset",
        palette=SPATIAL_COLORS,
        legend=False,
        showfliers=False,
        ax=ax
    )

    ax.set_title(
        readable_feature(feature)
    )

    ax.set_xlabel("")
    ax.set_ylabel("Feature value")

    ax.tick_params(
        axis="x",
        rotation=30
    )

fig.suptitle(
    "Structural Coherence and Orientation",
    fontsize=17,
    fontweight="bold"
)

save_spatial_figure(
    fig,
    "024_structural_coherence"
)


# ============================================================

# %% Original notebook cell 214
# 10. CONDITION-LEVEL STRUCTURAL PROFILES
# ============================================================

condition_plot_features = [

    "shannon_entropy_mean",
    "canny_edge_density_mean",
    "local_contrast_std_mean",
    "structure_coherence_mean_mean"
]

fig, axes = plt.subplots(
    4, 6,
    figsize=(25, 15),
    squeeze=False
)

for column, dataset in enumerate(DATASET_ORDER):

    subset = (
        spatial_condition_summary_df.loc[
            spatial_condition_summary_df[
                "dataset"
            ].eq(dataset)
        ]
        .sort_values("pixel_condition_rank")
    )

    x = np.arange(len(subset))

    for row, feature in enumerate(
        condition_plot_features
    ):

        ax = axes[row, column]

        ax.plot(
            x,
            subset[feature],
            marker="o",
            linewidth=2,
            color=SPATIAL_COLORS[dataset]
        )

        if row == 0:
            ax.set_title(dataset)

        if column == 0:
            ax.set_ylabel(
                readable_feature(
                    feature.removesuffix("_mean")
                )
            )

        ax.set_xticks(x)

        if row == 3:

            ax.set_xticklabels(
                subset["condition_normalized"],
                rotation=45,
                ha="right"
            )

        else:

            ax.set_xticklabels([])

fig.suptitle(
    "Spatial Feature Profiles Across Experimental Conditions",
    fontsize=18,
    fontweight="bold"
)

save_spatial_figure(
    fig,
    "025_condition_spatial_profiles"
)


# ============================================================

# %% Original notebook cell 215
# 11. HUMAN ACCURACY VS LOCAL CONTRAST
# ============================================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(19, 10)
)

for ax, dataset in zip(
    axes.flat,
    DATASET_ORDER
):

    subset = (
        spatial_condition_summary_df.loc[
            spatial_condition_summary_df[
                "dataset"
            ].eq(dataset)
        ]
        .sort_values("pixel_condition_rank")
    )

    x = np.arange(len(subset))

    second_ax = ax.twinx()

    line1 = ax.plot(
        x,
        subset["human_accuracy_pct"],
        marker="o",
        color="#0072B2",
        linewidth=2,
        label="Human accuracy"
    )

    line2 = second_ax.plot(
        x,
        subset["local_contrast_std_mean"],
        marker="s",
        color="#D55E00",
        linewidth=2,
        linestyle="--",
        label="Local contrast variability"
    )

    ax.axhline(
        100 / 16,
        linestyle=":",
        color="gray",
        label="Chance level"
    )

    ax.set_ylim(0, 105)

    ax.set_ylabel(
        "Human accuracy (%)",
        color="#0072B2"
    )

    second_ax.set_ylabel(
        "Local contrast std",
        color="#D55E00"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        subset["condition_normalized"],
        rotation=45,
        ha="right"
    )

    ax.set_title(dataset)

    lines = line1 + line2

    ax.legend(
        lines,
        [line.get_label() for line in lines],
        fontsize=8,
        loc="best"
    )

fig.suptitle(
    "Human Recognition and Local Contrast Variability",
    fontsize=17,
    fontweight="bold"
)

save_spatial_figure(
    fig,
    "026_human_accuracy_local_contrast"
)


# ============================================================

# %% Original notebook cell 216
# 12. TOP GLOBAL HUMAN-SPATIAL CORRELATIONS
# ============================================================

top_spatial = (
    spatial_global_corr_df.loc[
        spatial_global_corr_df["status"].eq("OK")
    ]
    .sort_values(
        "abs_spearman_rho",
        ascending=False
    )
    .head(20)
    .sort_values("spearman_rho")
)

fig, ax = plt.subplots(figsize=(12, 9))

y = np.arange(len(top_spatial))

ax.barh(
    y - 0.18,
    top_spatial["pearson_r"],
    height=0.35,
    color="#0072B2",
    label="Pearson"
)

ax.barh(
    y + 0.18,
    top_spatial["spearman_rho"],
    height=0.35,
    color="#E69F00",
    label="Spearman"
)

ax.set_yticks(y)

ax.set_yticklabels(
    top_spatial["feature"].map(
        readable_feature
    )
)

ax.axvline(
    0,
    color="black",
    linewidth=0.8
)

ax.set_xlim(-1, 1)

ax.set_xlabel(
    "Correlation with human accuracy"
)

ax.set_title(
    "Top 20 Human-Spatial Associations",
    fontweight="bold"
)

ax.legend()

save_spatial_figure(
    fig,
    "027_global_human_spatial_correlations"
)


# ============================================================
# 13. DATASET-SPECIFIC CORRELATION HEATMAP
# ============================================================

selected_spatial_features = (
    spatial_global_corr_df.loc[
        spatial_global_corr_df["status"].eq("OK")
    ]
    .sort_values(
        "abs_spearman_rho",
        ascending=False
    )
    .head(20)["feature"]
    .tolist()
)

dataset_corr_heatmap = (
    spatial_dataset_corr_df.loc[
        spatial_dataset_corr_df["feature"].isin(
            selected_spatial_features
        )
    ]
    .pivot(
        index="feature",
        columns="dataset",
        values="spearman_rho"
    )
    .reindex(
        index=selected_spatial_features,
        columns=DATASET_ORDER
    )
)

fig, ax = plt.subplots(figsize=(13, 11))

sns.heatmap(
    dataset_corr_heatmap,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.4,
    ax=ax,
    cbar_kws={"label": "Spearman rho"}
)

ax.set_yticklabels(
    [
        readable_feature(feature)
        for feature in dataset_corr_heatmap.index
    ],
    rotation=0
)

ax.set_title(
    "Human-Spatial Associations by Dataset",
    fontweight="bold"
)

ax.set_xlabel("")
ax.set_ylabel("")

save_spatial_figure(
    fig,
    "028_dataset_spatial_correlation_heatmap"
)


# ============================================================

# %% Original notebook cell 217
# 14. CATEGORY-SPECIFIC CORRELATION HEATMAP
# ============================================================

category_corr_heatmap = (
    spatial_category_corr_df.loc[
        spatial_category_corr_df["feature"].isin(
            selected_spatial_features
        )
    ]
    .pivot(
        index="feature",
        columns="category",
        values="spearman_rho"
    )
    .reindex(
        index=selected_spatial_features
    )
)

fig, ax = plt.subplots(figsize=(19, 11))

sns.heatmap(
    category_corr_heatmap,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.3,
    annot_kws={"size": 8},
    ax=ax,
    cbar_kws={"label": "Spearman rho"}
)

ax.set_yticklabels(
    [
        readable_feature(feature)
        for feature in category_corr_heatmap.index
    ],
    rotation=0
)

ax.set_title(
    "Human-Spatial Associations by Object Category",
    fontweight="bold"
)

ax.set_xlabel("Object category")
ax.set_ylabel("")

ax.tick_params(
    axis="x",
    rotation=45
)

save_spatial_figure(
    fig,
    "029_category_spatial_correlation_heatmap"
)


# ============================================================
# 15. FEATURE FAMILY ASSOCIATIONS
# ============================================================

family_plot = (
    spatial_family_summary_df
    .sort_values("mean_abs_spearman")
)

fig, ax = plt.subplots(figsize=(12, 7))

y = np.arange(len(family_plot))

ax.barh(
    y - 0.18,
    family_plot["mean_abs_spearman"],
    height=0.35,
    color="#0072B2",
    label="Mean absolute Spearman"
)

ax.barh(
    y + 0.18,
    family_plot["max_abs_spearman"],
    height=0.35,
    color="#E69F00",
    label="Maximum absolute Spearman"
)

ax.set_yticks(y)

ax.set_yticklabels(
    family_plot["family"]
)

ax.set_xlim(0, 1)

ax.set_xlabel(
    "Absolute correlation with human accuracy"
)

ax.set_title(
    "Human Recognition Associations by Feature Family",
    fontweight="bold"
)

ax.legend()

save_spatial_figure(
    fig,
    "030_spatial_family_associations"
)


# ============================================================

# %% Original notebook cell 218
# 16. SPATIAL FEATURE INTERDEPENDENCE
# ============================================================

selected_matrix_features = [

    feature
    for feature in CORE_SPATIAL_METRICS

    if feature in spatial_spearman_matrix.index
]

selected_matrix = (
    spatial_spearman_matrix.loc[
        selected_matrix_features,
        selected_matrix_features
    ]
)

matrix_labels = [
    readable_feature(feature)
    for feature in selected_matrix_features
]

fig, ax = plt.subplots(figsize=(16, 14))

mask = np.triu(
    np.ones_like(
        selected_matrix,
        dtype=bool
    ),
    k=1
)

sns.heatmap(
    selected_matrix,
    mask=mask,
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.3,
    xticklabels=matrix_labels,
    yticklabels=matrix_labels,
    ax=ax,
    cbar_kws={"label": "Spearman rho"}
)

ax.set_title(
    "Spatial Feature Interdependence",
    fontweight="bold"
)

ax.tick_params(
    axis="x",
    rotation=90
)

ax.tick_params(
    axis="y",
    rotation=0
)

save_spatial_figure(
    fig,
    "031_spatial_feature_interdependence"
)


# ============================================================

# %% Original notebook cell 219
# 17. REFERENCE VS FINAL SPATIAL CHARACTERISTICS
# ============================================================

reference_plot_features = [

    "shannon_entropy",
    "canny_edge_density",
    "local_contrast_std",
    "structure_coherence_mean"
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(16, 11)
)

for ax, feature in zip(
    axes.flat,
    reference_plot_features
):

    subset = (
        spatial_reference_final_df.loc[
            spatial_reference_final_df[
                "feature"
            ].eq(feature)
        ]
        .set_index("dataset")
        .reindex(DATASET_ORDER)
    )

    x = np.arange(len(subset))

    ax.bar(
        x - 0.2,
        subset["reference_mean"],
        width=0.4,
        color="#0072B2",
        label="Reference"
    )

    ax.bar(
        x + 0.2,
        subset["final_mean"],
        width=0.4,
        color="#D55E00",
        label="Final"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        subset.index,
        rotation=35,
        ha="right"
    )

    ax.set_title(
        readable_feature(feature)
    )

    ax.set_ylabel("Mean feature value")

    ax.legend(fontsize=9)

fig.suptitle(
    "Reference and Final Condition Characteristics",
    fontsize=17,
    fontweight="bold"
)

save_spatial_figure(
    fig,
    "032_reference_final_spatial_comparison"
)


# ============================================================

# %% Original notebook cell 220
# 18. CATEGORY-CONTROLLED EFFECT SIZES
# ============================================================

effect_heatmap = (
    spatial_category_effect_summary_df
    .pivot(
        index="family",
        columns="dataset",
        values="median_abs_hedges_g"
    )
    .reindex(columns=DATASET_ORDER)
)

fig, ax = plt.subplots(figsize=(13, 8))

sns.heatmap(
    effect_heatmap,
    annot=True,
    fmt=".2f",
    cmap="YlOrRd",
    linewidths=0.4,
    ax=ax,
    cbar_kws={
        "label": "Median absolute Hedges g"
    }
)

ax.set_title(
    "Category-Controlled Structural Effect Sizes",
    fontweight="bold"
)

ax.set_xlabel("")
ax.set_ylabel("Feature family")

save_spatial_figure(
    fig,
    "033_category_controlled_effect_sizes"
)


# ============================================================
# 19. FDR-CORRECTED SIGNIFICANT COMPARISONS
# ============================================================

significance_summary = (
    spatial_category_comparison_df
    .groupby("dataset")
    .agg(
        comparisons=("feature", "size"),
        welch_significant=(
            "welch_significant_fdr", "sum"
        ),
        mannwhitney_significant=(
            "mannwhitney_significant_fdr", "sum"
        )
    )
    .reindex(DATASET_ORDER)
)

significance_summary["welch_pct"] = (
    significance_summary["welch_significant"]
    / significance_summary["comparisons"]
    * 100
)

significance_summary["mannwhitney_pct"] = (
    significance_summary["mannwhitney_significant"]
    / significance_summary["comparisons"]
    * 100
)

fig, ax = plt.subplots(figsize=(13, 7))

x = np.arange(len(significance_summary))

bars1 = ax.bar(
    x - 0.2,
    significance_summary["welch_pct"],
    width=0.4,
    color="#0072B2",
    label="Welch t-test"
)

bars2 = ax.bar(
    x + 0.2,
    significance_summary["mannwhitney_pct"],
    width=0.4,
    color="#E69F00",
    label="Mann-Whitney U"
)

ax.bar_label(
    bars1,
    fmt="%.1f%%",
    fontsize=9
)

ax.bar_label(
    bars2,
    fmt="%.1f%%",
    fontsize=9
)

ax.set_xticks(x)

ax.set_xticklabels(
    significance_summary.index,
    rotation=25,
    ha="right"
)

ax.set_ylim(0, 110)

ax.set_ylabel(
    "Significant comparisons (%)"
)

ax.set_title(
    "Category-Controlled Comparisons After FDR Correction",
    fontweight="bold"
)

ax.legend()

save_spatial_figure(
    fig,
    "034_fdr_significant_comparisons"
)


# ============================================================

# %% Original notebook cell 221
# 20. PIXEL VS SPATIAL ASSOCIATION COMPARISON
# ============================================================

comparison_metrics = [

    "mean_abs_spearman",
    "max_abs_spearman",
    "mean_abs_pearson",
    "max_abs_pearson"
]

comparison_labels = [

    "Mean |Spearman|",
    "Max |Spearman|",
    "Mean |Pearson|",
    "Max |Pearson|"
]

comparison_plot = (
    feature_type_comparison_df
    .set_index("feature_type")
)

fig, ax = plt.subplots(figsize=(12, 7))

x = np.arange(len(comparison_metrics))

pixel_values = (
    comparison_plot.loc[
        "Pixel",
        comparison_metrics
    ]
    .to_numpy(dtype=float)
)

spatial_values = (
    comparison_plot.loc[
        "Spatial",
        comparison_metrics
    ]
    .to_numpy(dtype=float)
)

bars1 = ax.bar(
    x - 0.2,
    pixel_values,
    width=0.4,
    color="#56B4E9",
    label="Pixel features"
)

bars2 = ax.bar(
    x + 0.2,
    spatial_values,
    width=0.4,
    color="#009E73",
    label="Spatial features"
)

ax.bar_label(
    bars1,
    fmt="%.3f",
    padding=3
)

ax.bar_label(
    bars2,
    fmt="%.3f",
    padding=3
)

ax.set_xticks(x)

ax.set_xticklabels(
    comparison_labels
)

ax.set_ylim(0, 1)

ax.set_ylabel(
    "Absolute correlation"
)

ax.set_title(
    "Pixel vs Spatial Associations with Human Recognition",
    fontweight="bold"
)

ax.legend()

save_spatial_figure(
    fig,
    "035_pixel_spatial_association_comparison"
)


# ============================================================

# %% Original notebook cell 222
# 21. VISUAL INFORMATION VS STRUCTURAL ORGANIZATION
# ============================================================

# Phase scrambling provides an illustrative comparison
# of marginal intensity information and recognition.

phase_subset = (
    spatial_condition_summary_df.loc[
        spatial_condition_summary_df[
            "dataset"
        ].eq("phase-scrambling")
    ]
    .sort_values("pixel_condition_rank")
)

assert not phase_subset.empty

phase_metrics = [

    (
        "shannon_entropy_mean",
        "Shannon entropy"
    ),

    (
        "canny_edge_density_mean",
        "Edge density"
    ),

    (
        "structure_coherence_mean_mean",
        "Structural coherence"
    ),

    (
        "human_accuracy_pct",
        "Human accuracy (%)"
    )
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

x = np.arange(len(phase_subset))

for ax, (feature, label) in zip(
    axes.flat,
    phase_metrics
):

    ax.plot(
        x,
        phase_subset[feature],
        marker="o",
        color="#0072B2",
        linewidth=2.5
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        phase_subset["condition_normalized"],
        rotation=30,
        ha="right"
    )

    ax.set_title(label)

    ax.set_ylabel(label)

    if feature == "human_accuracy_pct":

        ax.axhline(
            100 / 16,
            color="#D55E00",
            linestyle="--",
            label="Chance level"
        )

        ax.set_ylim(0, 105)

        ax.legend()

fig.suptitle(
    "Phase Scrambling: Information and Structural Organization",
    fontsize=17,
    fontweight="bold"
)

save_spatial_figure(
    fig,
    "036_phase_scrambling_information_structure"
)


# ============================================================

# %% Original notebook cell 223
# ============================================================
# 22. FINAL VALIDATION
# ============================================================

assert len(spatial_saved_figures) == 20
assert len(set(spatial_saved_figures)) == 20

for filename in spatial_saved_figures:

    for extension in ["png", "svg"]:

        path = (
            IP_FIGURES_DIR
            / f"{filename}.{extension}"
        )

        assert path.is_file()
        assert path.stat().st_size > 0

assert len(spatial_analysis_df) == 7360

assert len(
    EXPECTED_PIXEL_KEYS
    | EXPECTED_SPATIAL_KEYS
) == 245

assert spatial_analysis_df[
    "human_trials"
].sum() == 29440

assert spatial_analysis_df[
    "correct_responses"
].sum() == 17069


# ============================================================
# WELCH RESULT CONSISTENCY VALIDATION
# ============================================================

assert len(spatial_category_comparison_df) == 12768

valid_welch_tests = int(
    spatial_category_comparison_df[
        "welch_status"
    ].eq("OK").sum()
)

undefined_welch_tests = int(
    spatial_category_comparison_df[
        "welch_status"
    ].ne("OK").sum()
)

significant_welch_tests = int(
    spatial_category_comparison_df[
        "welch_significant_fdr"
    ].sum()
)

significant_mannwhitney_tests = int(
    spatial_category_comparison_df[
        "mannwhitney_significant_fdr"
    ].sum()
)

assert (
    valid_welch_tests + undefined_welch_tests
) == 12768

assert valid_welch_tests == (
    spatial_statistics_readiness[
        "valid_welch_tests"
    ]
)

assert significant_welch_tests == (
    spatial_statistics_readiness[
        "significant_welch_tests_fdr"
    ]
)

assert significant_mannwhitney_tests == (
    spatial_statistics_readiness[
        "significant_mannwhitney_tests_fdr"
    ]
)

assert significance_summary[
    "welch_significant"
].sum() == significant_welch_tests

assert significance_summary[
    "mannwhitney_significant"
].sum() == significant_mannwhitney_tests


# ============================================================
# SAVED CSV CONSISTENCY VALIDATION
# ============================================================

comparison_path = (
    IP_TABLES_DIR
    / "044_category_controlled_spatial_comparison.csv"
)

assert comparison_path.is_file()

saved_comparison = pd.read_csv(
    comparison_path,
    low_memory=False,
    float_precision="round_trip"
)

comparison_keys = [
    "dataset",
    "category",
    "feature"
]

current_comparison = (
    spatial_category_comparison_df
    .sort_values(comparison_keys)
    .reset_index(drop=True)
)

saved_comparison = (
    saved_comparison
    .sort_values(comparison_keys)
    .reset_index(drop=True)
)

assert len(saved_comparison) == 12768

pd.testing.assert_frame_equal(
    current_comparison[comparison_keys],
    saved_comparison[comparison_keys]
)

comparison_numeric_columns = [
    "welch_t",
    "welch_p",
    "welch_q",
    "mannwhitney_u",
    "mannwhitney_p",
    "mannwhitney_q",
    "hedges_g",
    "rank_biserial"
]

for column in comparison_numeric_columns:

    np.testing.assert_allclose(
        current_comparison[column].to_numpy(
            dtype=float
        ),
        saved_comparison[column].to_numpy(
            dtype=float
        ),
        rtol=1e-10,
        atol=0,
        equal_nan=True
    )

comparison_status_columns = [
    "welch_status",
    "mannwhitney_status",
    "welch_significant_fdr",
    "mannwhitney_significant_fdr"
]

for column in comparison_status_columns:

    pd.testing.assert_series_equal(
        current_comparison[column],
        saved_comparison[column],
        check_dtype=False
    )


# ============================================================
# 23. VISUALIZATION READINESS
# ============================================================

spatial_visualization_readiness = {

    "spatial_visualization_ready":
        True,

    "spatial_statistics_ready":
        True,

    "images":
        7360,

    "spatial_features":
        133,

    "pixel_features_preserved":
        112,

    "combined_feature_count":
        245,

    "datasets":
        6,

    "categories":
        16,

    "conditions":
        41,

    "human_trials":
        29440,

    "correct_responses":
        17069,

    "category_controlled_comparisons":
        len(spatial_category_comparison_df),

    "figures_created":
        len(spatial_saved_figures),

    "figure_formats": [
        "PNG",
        "SVG"
    ],

    "png_resolution_dpi":
        300,

    "figure_files_created":
        len(spatial_saved_figures) * 2,

    "figure_names":
        spatial_saved_figures.copy(),

    "correlation_inference":
        "Exploratory",

    "effect_size_inference":
        "Exploratory",

    "welch_implementation":
        "Numerically stable Welch-Satterthwaite",

    "valid_welch_tests":
        valid_welch_tests,

    "undefined_welch_tests":
        undefined_welch_tests,

    "significant_welch_tests_fdr":
        significant_welch_tests,

    "significant_mannwhitney_tests_fdr":
        significant_mannwhitney_tests,

    "statistics_visualization_consistent":
        True,

    "saved_csv_consistent":
        True,

    "statistical_independence_proven":
        False,

    "image_decode_required":
        False,

    "features_removed":
        False,

    "resize_applied":
        False,

    "next_phase":
        "Frequency domain and spectral feature analysis"
}

SPATIAL_VISUALIZATION_READINESS_PATH = (
    IMAGE_PROCESSING_DIR
    / "spatial_visualization_readiness.json"
)

SPATIAL_VISUALIZATION_READINESS_PATH.write_text(
    json.dumps(
        spatial_visualization_readiness,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

assert SPATIAL_VISUALIZATION_READINESS_PATH.is_file()

saved_readiness = json.loads(
    SPATIAL_VISUALIZATION_READINESS_PATH.read_text(
        encoding="utf-8"
    )
)

assert saved_readiness == spatial_visualization_readiness


# ============================================================
# VALIDATION SUMMARY
# ============================================================

print("=" * 65)
print("SPATIAL CONSISTENCY VALIDATION")
print("=" * 65)

print("Memory and CSV consistency: PASSED")
print("Statistics and visualization consistency: PASSED")
print("Readiness report consistency: PASSED")

print("Registered tables:", len(spatial_saved_tables))
print("Registered figures:", len(spatial_saved_figures))

print("Valid Welch tests:", valid_welch_tests)
print("Undefined Welch tests:", undefined_welch_tests)

print("Significant Welch tests:", significant_welch_tests)

print(
    "Significant Mann-Whitney tests:",
    significant_mannwhitney_tests
)

print("Images reprocessed: 0")
print("Combined features preserved: 245")

print("=" * 65)

# %% Original notebook cell 224
# 24. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("SPATIAL VISUALIZATION SUMMARY")
print("=" * 70)

for key, value in (
    spatial_visualization_readiness.items()
):

    if key != "figure_names":

        print(
            f"{key:<40}: {value}"
        )

print("\nSAVED FIGURES")

for filename in spatial_saved_figures:

    print(
        f"✓ {filename}.png / .svg"
    )

print("\n✓ Spatial distributions visualized.")

print("✓ Texture and structural features visualized.")

print("✓ Human-spatial associations visualized.")

print("✓ Category-controlled effect sizes visualized.")

print("✓ Pixel and spatial associations compared.")

print("✓ All 245 features preserved.")

print("✓ No images reprocessed.")

print("\nNEXT: Frequency Domain and Spectral Analysis")

print("=" * 70)
