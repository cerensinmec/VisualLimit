# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 173

# ============================================================
# 44 — PIXEL FEATURE VISUALIZATION
# VisualLimit
# ============================================================

import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.ticker import PercentFormatter

start = time.perf_counter()

# ============================================================
# 1. READINESS AND VISUAL CONFIGURATION
# ============================================================

assert pixel_statistics_readiness["pixel_statistics_ready"]
assert len(analysis_df) == 7360
assert len(pixel_condition_summary_df) == 41

sns.set_theme(
    style="whitegrid",
    context="notebook"
)

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none"
})

DATASET_COLORS = dict(zip(
    DATASET_ORDER,
    sns.color_palette("colorblind", 6)
))

saved_figures = []

def finalize_figure(fig, filename):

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

    saved_figures.append(filename)

    plt.show()
    plt.close(fig)


def dataset_labels(ax):

    ax.tick_params(axis="x", rotation=25)


print("=" * 65)
print("PIXEL FEATURE VISUALIZATION")
print("=" * 65)


# ============================================================

# %% Original notebook cell 174
# 2. IMAGE RESOLUTION DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(figsize=(8, 4))

ax.bar(
    dimension_df["resolution"],
    dimension_df["image_count"],
    color="#4477AA",
    width=0.5
)

for i, row in dimension_df.reset_index(drop=True).iterrows():

    ax.text(
        i,
        row["image_count"],
        f"{row['image_count']:,}\n"
        f"({row['image_pct']:.1f}%)",
        ha="center",
        va="bottom"
    )

ax.set_ylim(
    0,
    dimension_df["image_count"].max() * 1.2
)

ax.set_title("Native Image Resolution Distribution")
ax.set_xlabel("Resolution")
ax.set_ylabel("Number of Images")

finalize_figure(
    fig,
    "002_image_resolution_distribution"
)


# ============================================================
# 3. NATIVE CHANNEL DISTRIBUTION
# ============================================================

channel_plot = (
    channel_distribution_df
    .pivot_table(
        index="dataset",
        columns="native_mode",
        values="image_count",
        aggfunc="sum",
        fill_value=0
    )
    .reindex(DATASET_ORDER)
)

fig, ax = plt.subplots(figsize=(11, 5))

channel_plot.plot(
    kind="bar",
    stacked=True,
    ax=ax,
    color=["#777777", "#4477AA"]
)

ax.set_title("Native Channel Structure by Dataset")
ax.set_xlabel("Dataset")
ax.set_ylabel("Number of Images")
ax.legend(title="Native Mode")

dataset_labels(ax)

finalize_figure(
    fig,
    "003_native_channel_distribution"
)


# ============================================================

# %% Original notebook cell 175
# 4. FEATURE QUALITY AND VARIABILITY
# ============================================================

feature_counts = [
    len(EXPECTED_PIXEL_KEYS),
    len(PIXEL_NUMERIC_FEATURES),
    len(variable_features),
    len(constant_features)
]

feature_labels = [
    "All features",
    "Numeric features",
    "Variable numeric",
    "Constant features"
]

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.barh(
    feature_labels,
    feature_counts,
    color=[
        "#4477AA",
        "#66AADD",
        "#228833",
        "#999999"
    ]
)

ax.bar_label(bars, padding=4)
ax.set_xlim(0, max(feature_counts) * 1.2)

ax.invert_yaxis()
ax.set_title("Pixel Feature Quality and Variability")
ax.set_xlabel("Number of Features")

finalize_figure(
    fig,
    "004_pixel_feature_variability"
)


# ============================================================
# 5. GLOBAL GRAYSCALE FEATURE DISTRIBUTIONS
# ============================================================

distribution_metrics = {
    "gray_mean": "Mean Intensity",
    "gray_std": "Intensity Standard Deviation",
    "gray_dynamic_range": "Dynamic Range",
    "gray_robust_range": "Robust Dynamic Range",
    "gray_skewness": "Intensity Skewness",
    "gray_kurtosis": "Intensity Excess Kurtosis"
}

fig, axes = plt.subplots(
    2, 3,
    figsize=(17, 9)
)

for ax, (feature, label) in zip(
    axes.flat,
    distribution_metrics.items()
):

    sns.histplot(
        data=analysis_df,
        x=feature,
        bins=50,
        color="#4477AA",
        ax=ax
    )

    median = analysis_df[feature].median()

    ax.axvline(
        median,
        color="#CC6677",
        linestyle="--",
        label=f"Median: {median:.3f}"
    )

    ax.set_title(label)
    ax.set_xlabel(label)
    ax.set_ylabel("Image Count")
    ax.legend()

fig.suptitle(
    "Global Grayscale Feature Distributions",
    fontsize=17,
    fontweight="bold"
)

finalize_figure(
    fig,
    "005_global_grayscale_distributions"
)


# ============================================================

# %% Original notebook cell 176
# 6. PIXEL INTENSITY BY DATASET
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(17, 6)
)

for ax, feature, label in [
    (axes[0], "gray_mean", "Mean Intensity"),
    (axes[1], "gray_std", "Intensity Standard Deviation")
]:

    sns.boxplot(
        data=analysis_df,
        x="dataset",
        y=feature,
        hue="dataset",
        order=DATASET_ORDER,
        hue_order=DATASET_ORDER,
        palette=DATASET_COLORS,
        legend=False,
        ax=ax
    )

    ax.set_title(label)
    ax.set_xlabel("Dataset")
    ax.set_ylabel(label)

    dataset_labels(ax)

fig.suptitle(
    "Pixel Intensity Characteristics by Dataset",
    fontsize=16,
    fontweight="bold"
)

finalize_figure(
    fig,
    "006_pixel_intensity_by_dataset"
)


# ============================================================
# 7. DYNAMIC RANGE BY DATASET
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(17, 6)
)

for ax, feature, label in [
    (
        axes[0],
        "gray_dynamic_range",
        "Full Dynamic Range"
    ),
    (
        axes[1],
        "gray_robust_range",
        "Robust Dynamic Range"
    )
]:

    sns.violinplot(
        data=analysis_df,
        x="dataset",
        y=feature,
        hue="dataset",
        order=DATASET_ORDER,
        hue_order=DATASET_ORDER,
        palette=DATASET_COLORS,
        legend=False,
        inner="quartile",
        cut=0,
        ax=ax
    )

    ax.set_title(label)
    ax.set_xlabel("Dataset")
    ax.set_ylabel(label)

    dataset_labels(ax)

fig.suptitle(
    "Dynamic Range Characteristics",
    fontsize=16,
    fontweight="bold"
)

finalize_figure(
    fig,
    "007_dynamic_range_by_dataset"
)


# ============================================================

# %% Original notebook cell 177
# 8. PIXEL DISTRIBUTION SHAPE
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(17, 6)
)

for ax, feature, label in [
    (axes[0], "gray_skewness", "Intensity Skewness"),
    (axes[1], "gray_kurtosis", "Intensity Excess Kurtosis")
]:

    sns.boxplot(
        data=analysis_df,
        x="dataset",
        y=feature,
        hue="dataset",
        order=DATASET_ORDER,
        hue_order=DATASET_ORDER,
        palette=DATASET_COLORS,
        legend=False,
        showfliers=True,
        ax=ax
    )

    ax.set_title(label)
    ax.set_xlabel("Dataset")
    ax.set_ylabel(label)

    dataset_labels(ax)

fig.suptitle(
    "Higher-Order Pixel Distribution Statistics",
    fontsize=16,
    fontweight="bold"
)

finalize_figure(
    fig,
    "008_pixel_distribution_shape"
)


# ============================================================
# 9. PIXEL INTENSITY EXTREMES
# ============================================================

extreme_metrics = {
    "gray_black_ratio": "Black Pixel Ratio",
    "gray_white_ratio": "White Pixel Ratio",
    "gray_near_black_ratio": "Near-Black Pixel Ratio",
    "gray_near_white_ratio": "Near-White Pixel Ratio"
}

fig, axes = plt.subplots(
    2, 2,
    figsize=(16, 11)
)

for ax, (feature, label) in zip(
    axes.flat,
    extreme_metrics.items()
):

    sns.boxplot(
        data=analysis_df,
        x="dataset",
        y=feature,
        hue="dataset",
        order=DATASET_ORDER,
        hue_order=DATASET_ORDER,
        palette=DATASET_COLORS,
        legend=False,
        ax=ax
    )

    ax.set_title(label)
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Pixel Proportion")

    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )

    dataset_labels(ax)

fig.suptitle(
    "Extreme Pixel Intensity Analysis",
    fontsize=16,
    fontweight="bold"
)

finalize_figure(
    fig,
    "009_extreme_pixel_intensities"
)


# ============================================================

# %% Original notebook cell 178
# 10. CONDITION-LEVEL PIXEL CHARACTERISTICS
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
        pixel_condition_summary_df.loc[
            pixel_condition_summary_df["dataset"].eq(dataset)
        ]
        .sort_values("pixel_condition_rank")
    )

    x = np.arange(len(subset))

    ax.plot(
        x,
        subset["gray_mean_mean"],
        marker="o",
        label="Mean intensity",
        color="#4477AA"
    )

    ax.plot(
        x,
        subset["gray_std_mean"],
        marker="s",
        label="Intensity SD",
        color="#CC6677"
    )

    ax.plot(
        x,
        subset["gray_dynamic_range_mean"],
        marker="^",
        label="Dynamic range",
        color="#228833"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        subset["condition_normalized"],
        rotation=35
    )

    ax.set_title(dataset)
    ax.set_xlabel("Experimental Condition")
    ax.set_ylabel("Mean Feature Value")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)

fig.suptitle(
    "Pixel Characteristics Across Experimental Conditions",
    fontsize=17,
    fontweight="bold"
)

finalize_figure(
    fig,
    "010_condition_pixel_characteristics"
)


# ============================================================

# %% Original notebook cell 179
# 11. HUMAN ACCURACY AND PIXEL CONTRAST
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
        pixel_condition_summary_df.loc[
            pixel_condition_summary_df["dataset"].eq(dataset)
        ]
        .sort_values("pixel_condition_rank")
    )

    x = np.arange(len(subset))

    ax.plot(
        x,
        subset["human_accuracy_pct"],
        color="#4477AA",
        marker="o",
        linewidth=2,
        label="Human accuracy"
    )

    ax.set_ylim(0, 105)
    ax.set_ylabel(
        "Human Accuracy (%)",
        color="#4477AA"
    )

    ax.axhline(
        100 / 16,
        linestyle="--",
        color="#888888",
        label="Chance level"
    )

    ax2 = ax.twinx()

    ax2.plot(
        x,
        subset["gray_std_mean"],
        color="#CC6677",
        marker="s",
        linewidth=2,
        label="Pixel intensity SD"
    )

    ax2.set_ylim(0, 0.5)

    ax2.set_ylabel(
        "Mean Pixel Intensity SD",
        color="#CC6677"
    )

    ax2.grid(False)

    ax.set_xticks(x)

    ax.set_xticklabels(
        subset["condition_normalized"],
        rotation=35
    )

    ax.set_title(dataset)
    ax.set_xlabel("Experimental Condition")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax.legend(
        lines1 + lines2,
        labels1 + labels2,
        fontsize=8,
        loc="best"
    )

fig.suptitle(
    "Human Recognition and Pixel Contrast",
    fontsize=17,
    fontweight="bold"
)

finalize_figure(
    fig,
    "011_human_accuracy_pixel_contrast"
)


# ============================================================

# %% Original notebook cell 180
# 12. GLOBAL HUMAN-PIXEL CORRELATIONS
# ============================================================

# Use grayscale metrics to avoid repeated RGB information.
# All correlations remain available in the saved tables.

global_plot_df = (
    pixel_global_corr_df.loc[
        pixel_global_corr_df["feature"].str.startswith("gray_")
        & pixel_global_corr_df["status"].eq("OK")
    ]
    .nlargest(15, "abs_spearman_rho")
    .sort_values("spearman_rho")
)

fig, ax = plt.subplots(figsize=(11, 8))

y = np.arange(len(global_plot_df))

ax.barh(
    y - 0.18,
    global_plot_df["pearson_r"],
    height=0.35,
    label="Pearson",
    color="#4477AA"
)

ax.barh(
    y + 0.18,
    global_plot_df["spearman_rho"],
    height=0.35,
    label="Spearman",
    color="#CC6677"
)

ax.set_yticks(y)
ax.set_yticklabels(global_plot_df["feature"])

ax.axvline(0, color="black", linewidth=0.8)

ax.set_xlim(-1, 1)
ax.set_xlabel("Correlation Coefficient")
ax.set_title("Global Human-Pixel Associations")
ax.legend()

finalize_figure(
    fig,
    "012_global_human_pixel_correlations"
)


# ============================================================
# 13. DATASET-SPECIFIC CORRELATION HEATMAP
# ============================================================

heatmap_features = [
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
    "gray_near_white_ratio"
]

dataset_heatmap = (
    pixel_dataset_corr_df.loc[
        pixel_dataset_corr_df["feature"].isin(
            heatmap_features
        )
    ]
    .pivot(
        index="feature",
        columns="dataset",
        values="spearman_rho"
    )
    .reindex(
        index=heatmap_features,
        columns=DATASET_ORDER
    )
)

fig, ax = plt.subplots(figsize=(13, 9))

sns.heatmap(
    dataset_heatmap,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    mask=dataset_heatmap.isna(),
    cbar_kws={"label": "Spearman rho"},
    ax=ax
)

ax.set_title(
    "Dataset-Specific Human-Pixel Associations"
)

ax.set_xlabel("Dataset")
ax.set_ylabel("Pixel Feature")

dataset_labels(ax)

finalize_figure(
    fig,
    "013_dataset_correlation_heatmap"
)


# ============================================================

# %% Original notebook cell 181
# 14. CATEGORY-SPECIFIC CORRELATION HEATMAP
# ============================================================

category_heatmap = (
    pixel_category_corr_df.loc[
        pixel_category_corr_df["feature"].isin(
            heatmap_features
        )
    ]
    .pivot(
        index="feature",
        columns="category",
        values="spearman_rho"
    )
    .reindex(index=heatmap_features)
)

fig, ax = plt.subplots(figsize=(19, 9))

sns.heatmap(
    category_heatmap,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.4,
    mask=category_heatmap.isna(),
    cbar_kws={"label": "Spearman rho"},
    ax=ax
)

ax.set_title(
    "Category-Specific Human-Pixel Associations"
)

ax.set_xlabel("Object Category")
ax.set_ylabel("Pixel Feature")
ax.tick_params(axis="x", rotation=45)

finalize_figure(
    fig,
    "014_category_correlation_heatmap"
)


# ============================================================
# 15. PIXEL FEATURE INTERDEPENDENCE
# ============================================================

selected_features = [
    feature
    for feature in heatmap_features
    if feature in pixel_spearman_matrix.index
]

selected_matrix = pixel_spearman_matrix.loc[
    selected_features,
    selected_features
]

mask = np.triu(
    np.ones_like(
        selected_matrix,
        dtype=bool
    ),
    k=1
)

fig, ax = plt.subplots(figsize=(12, 10))

sns.heatmap(
    selected_matrix,
    mask=mask | selected_matrix.isna(),
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.4,
    cbar_kws={"label": "Spearman rho"},
    ax=ax
)

ax.set_title(
    "Grayscale Pixel Feature Interdependence"
)

ax.tick_params(axis="x", rotation=60)

finalize_figure(
    fig,
    "015_pixel_feature_interdependence"
)


# ============================================================

# %% Original notebook cell 182
# 16. REFERENCE VS FINAL HUMAN PERFORMANCE
# ============================================================

reference_plot_df = (
    pixel_reference_final_df.loc[
        pixel_reference_final_df["feature"].eq("gray_std")
    ]
    .set_index("dataset")
    .reindex(DATASET_ORDER)
    .reset_index()
)

fig, ax = plt.subplots(figsize=(13, 6))

x = np.arange(len(reference_plot_df))
width = 0.35

bars1 = ax.bar(
    x - width / 2,
    reference_plot_df["reference_human_accuracy"] * 100,
    width,
    color="#4477AA",
    label="Reference condition"
)

bars2 = ax.bar(
    x + width / 2,
    reference_plot_df["final_human_accuracy"] * 100,
    width,
    color="#CC6677",
    label="Final condition"
)

ax.bar_label(
    bars1,
    fmt="%.1f%%",
    padding=3,
    fontsize=9
)

ax.bar_label(
    bars2,
    fmt="%.1f%%",
    padding=3,
    fontsize=9
)

ax.axhline(
    100 / 16,
    color="#777777",
    linestyle="--",
    label="Chance level (6.25%)"
)

ax.set_xticks(x)
ax.set_xticklabels(DATASET_ORDER, rotation=25)

ax.set_ylim(0, 110)
ax.set_ylabel("Human Recognition Accuracy (%)")

ax.set_title(
    "Human Recognition: Reference vs Final Condition"
)

ax.legend()

finalize_figure(
    fig,
    "016_reference_final_human_performance"
)


# ============================================================

# %% Original notebook cell 183
# 17. FINAL VALIDATION
# ============================================================

assert len(saved_figures) == 15
assert len(set(saved_figures)) == 15

for filename in saved_figures:

    for extension in ["png", "svg"]:

        path = (
            IP_FIGURES_DIR
            / f"{filename}.{extension}"
        )

        assert path.is_file()
        assert path.stat().st_size > 0

elapsed_seconds = time.perf_counter() - start


# ============================================================
# 18. VISUALIZATION READINESS
# ============================================================

pixel_visualization_readiness = {
    "pixel_visualization_ready": True,
    "images": int(len(analysis_df)),
    "datasets": len(DATASET_ORDER),
    "categories": int(
        analysis_df["category"].nunique()
    ),
    "conditions": len(pixel_condition_summary_df),
    "total_pixel_features": len(EXPECTED_PIXEL_KEYS),
    "statistical_tables": len(saved_tables),
    "generated_figures": len(saved_figures),
    "generated_figure_files": len(saved_figures) * 2,
    "figure_formats": ["png", "svg"],
    "png_dpi": 300,
    "figure_names": saved_figures,
    "image_decode_required": False,
    "features_removed": False,
    "correlation_inference": "Exploratory",
    "elapsed_seconds": round(elapsed_seconds, 2),
    "next_phase": "Spatial and structural feature analysis"
}

PIXEL_VISUALIZATION_READINESS_PATH = (
    IMAGE_PROCESSING_DIR
    / "pixel_visualization_readiness.json"
)

PIXEL_VISUALIZATION_READINESS_PATH.write_text(
    json.dumps(
        pixel_visualization_readiness,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


# ============================================================
# 19. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("PIXEL VISUALIZATION SUMMARY")
print("=" * 65)

for key, value in pixel_visualization_readiness.items():

    if key != "figure_names":
        print(f"{key:<35}: {value}")

print("\nSAVED FIGURES")

for filename in saved_figures:
    print("✓", filename)

print("\n✓ All visualizations generated.")
print("✓ PNG and SVG files validated.")
print("✓ Original pixel features preserved.")
print("✓ Pixel visualization completed.")

print("\nNEXT: Spatial and Structural Feature Analysis")
print("=" * 65)
