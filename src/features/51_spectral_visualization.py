# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 272
# ============================================================
# SPECTRAL FEATURE VISUALIZATION ENVIRONMENT
# ============================================================

import matplotlib.pyplot as plt
import seaborn as sns

spectral_visualization_start = time.perf_counter()

assert spectral_statistics_readiness[
    "spectral_statistics_ready"
]

assert len(spectral_analysis_df) == 7360

assert len(EXPECTED_SPECTRAL_KEYS) == 162

assert len(ALL_IMAGE_FEATURE_KEYS) == 407

assert spectral_analysis_df[
    "human_trials"
].sum() == 29440

assert spectral_analysis_df[
    "correct_responses"
].sum() == 17069

SPECTRAL_VIS_DIR = SPECTRAL_DIR / "visualizations"

SPECTRAL_VIS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

spectral_saved_figures = []

SPECTRAL_DATASET_ORDER = sorted(
    spectral_analysis_df["dataset"].unique()
)

SPECTRAL_PALETTE = dict(zip(
    SPECTRAL_DATASET_ORDER,
    sns.color_palette(
        "colorblind",
        len(SPECTRAL_DATASET_ORDER)
    )
))

def save_spectral_figure(fig, filename):

    for extension in ["png", "svg"]:

        path = (
            SPECTRAL_VIS_DIR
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

    if filename not in spectral_saved_figures:

        spectral_saved_figures.append(filename)

    plt.show()
    plt.close(fig)


print("=" * 65)
print("SPECTRAL VISUALIZATION ENVIRONMENT")
print("=" * 65)

print("Images:", len(spectral_analysis_df))
print("Spectral features:", len(EXPECTED_SPECTRAL_KEYS))
print("Total features:", len(ALL_IMAGE_FEATURE_KEYS))
print("Datasets:", len(SPECTRAL_DATASET_ORDER))
print("Output directory:", SPECTRAL_VIS_DIR)

print("\nSpectral visualization environment ready.")

# %% Original notebook cell 274
# ============================================================
# FREQUENCY BAND ENERGY DISTRIBUTION
# ============================================================

band_columns = {
    "spectral_very_low_band_ratio": "Very Low",
    "spectral_low_band_ratio": "Low",
    "spectral_mid_band_ratio": "Mid",
    "spectral_high_band_ratio": "High"
}

assert set(band_columns).issubset(
    spectral_analysis_df.columns
)

spectral_band_plot_df = (
    spectral_analysis_df
    .groupby("dataset")[list(band_columns)]
    .mean()
    .reindex(SPECTRAL_DATASET_ORDER)
    .rename(columns=band_columns)
    * 100
)

assert np.isfinite(
    spectral_band_plot_df.to_numpy()
).all()

assert spectral_band_plot_df.ge(0).all().all()

display(spectral_band_plot_df.round(3))

fig, ax = plt.subplots(figsize=(12, 6))

spectral_band_plot_df.plot(
    kind="bar",
    stacked=True,
    color=[
        "#a5b4fc",
        "#818cf8",
        "#6366f1",
        "#4338ca"
    ],
    width=0.7,
    ax=ax
)

ax.set_title(
    "Mean Frequency Band Energy by Dataset",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Distortion dataset")
ax.set_ylabel("Mean energy ratio (%)")

ax.tick_params(axis="x", rotation=25)

ax.legend(
    title="Frequency band",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

ax.grid(axis="y", alpha=0.2)

sns.despine(ax=ax)

fig.tight_layout()

save_spectral_figure(
    fig,
    "001_frequency_band_energy_distribution"
)

# Energy ratio sum diagnostic

band_sum = spectral_band_plot_df.sum(axis=1)

print("\nFrequency band ratio sums (%):")

display(band_sum.round(6))

print("Frequency band visualization completed.")

# %% Original notebook cell 276
# ============================================================
# FREQUENCY BAND AND HUMAN ACCURACY ASSOCIATIONS
# ============================================================

band_corr_plot_df = spectral_dataset_corr_df.loc[
    spectral_dataset_corr_df["feature"].isin(
        band_columns
    )
    & spectral_dataset_corr_df["status"].eq("OK")
].copy()

band_corr_plot_df["frequency_band"] = (
    band_corr_plot_df["feature"].map(band_columns)
)

band_corr_matrix = (
    band_corr_plot_df.pivot(
        index="dataset",
        columns="frequency_band",
        values="spearman_rho"
    )
    .reindex(
        index=SPECTRAL_DATASET_ORDER,
        columns=list(band_columns.values())
    )
)

display(band_corr_matrix.round(3))

fig, ax = plt.subplots(figsize=(10, 6))

sns.heatmap(
    band_corr_matrix,
    annot=True,
    fmt=".3f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    mask=band_corr_matrix.isna(),
    cbar_kws={
        "label": "Spearman correlation"
    },
    ax=ax
)

ax.set_title(
    "Frequency Band Energy and Human Recognition",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Frequency band")
ax.set_ylabel("Distortion dataset")

ax.tick_params(axis="x", rotation=0)
ax.tick_params(axis="y", rotation=0)

fig.tight_layout()

save_spectral_figure(
    fig,
    "002_frequency_band_human_correlation"
)

print("Frequency band correlation visualization completed.")
print("Saved figures:", len(spectral_saved_figures))

# %% Original notebook cell 278
# ============================================================
# RADIAL FREQUENCY ENERGY PROFILES
# ============================================================

radial_bins = SPECTRAL_PARAMETERS["radial_bins"]

radial_energy_columns = [
    f"spectral_radial_energy_{i:02d}"
    for i in range(radial_bins)
]

assert radial_bins == 32

assert set(radial_energy_columns).issubset(
    spectral_analysis_df.columns
)

radial_values = spectral_analysis_df[
    radial_energy_columns
].to_numpy(dtype=float)

assert np.isfinite(radial_values).all()

assert (radial_values >= 0).all()

assert np.allclose(
    radial_values.sum(axis=1),
    1.0,
    atol=1e-8
)

# ------------------------------------------------------------
# 1. FREQUENCY AXIS
# ------------------------------------------------------------

maximum_radial_frequency = np.sqrt(0.5**2 + 0.5**2)

radial_plot_edges = np.linspace(
    0,
    maximum_radial_frequency
    + SPECTRAL_PARAMETERS["epsilon"],
    radial_bins + 1
)

radial_plot_centers = (
    radial_plot_edges[:-1]
    + radial_plot_edges[1:]
) / 2


# ------------------------------------------------------------
# 2. DATASET-LEVEL ENERGY PROFILES
# ------------------------------------------------------------

radial_profile_df = (
    spectral_analysis_df
    .groupby("dataset")[radial_energy_columns]
    .mean()
    .reindex(SPECTRAL_DATASET_ORDER)
    * 100
)

assert np.allclose(
    radial_profile_df.sum(axis=1),
    100.0,
    atol=1e-6
)


# ------------------------------------------------------------
# 3. RADIAL PROFILE VISUALIZATION
# ------------------------------------------------------------

fig, axes = plt.subplots(
    2, 3,
    figsize=(17, 9),
    sharex=True,
    sharey=True
)

for ax, dataset in zip(
    axes.flat,
    SPECTRAL_DATASET_ORDER
):

    energy = radial_profile_df.loc[
        dataset
    ].to_numpy()

    color = SPECTRAL_PALETTE[dataset]

    ax.plot(
        radial_plot_centers,
        energy,
        color=color,
        linewidth=2
    )

    ax.fill_between(
        radial_plot_centers,
        0,
        energy,
        color=color,
        alpha=0.18
    )

    for boundary in SPECTRAL_PARAMETERS[
        "frequency_boundaries"
    ]:

        ax.axvline(
            boundary,
            color="gray",
            linestyle="--",
            linewidth=0.8,
            alpha=0.6
        )

    ax.set_title(
        dataset,
        fontweight="bold"
    )

    ax.set_xlim(
        0,
        maximum_radial_frequency
    )

    ax.set_ylim(bottom=0)

    ax.grid(alpha=0.2)

    sns.despine(ax=ax)

fig.suptitle(
    "Radial Frequency Energy Profiles",
    fontsize=17,
    fontweight="bold"
)

fig.supxlabel("Radial frequency (cycles/pixel)")
fig.supylabel("Mean AC energy per bin (%)")

fig.tight_layout(
    rect=[0.02, 0.02, 1, 0.95]
)

save_spectral_figure(
    fig,
    "003_radial_frequency_energy_profiles"
)


# ------------------------------------------------------------
# 4. CUMULATIVE ENERGY PROFILES
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(12, 7)
)

for dataset in SPECTRAL_DATASET_ORDER:

    energy = radial_profile_df.loc[
        dataset
    ].to_numpy()

    cumulative_energy = np.concatenate([
        [0.0],
        np.cumsum(energy)
    ])

    ax.plot(
        radial_plot_edges,
        cumulative_energy,
        label=dataset,
        color=SPECTRAL_PALETTE[dataset],
        linewidth=2,
        drawstyle="steps-post"
    )

for boundary in SPECTRAL_PARAMETERS[
    "frequency_boundaries"
]:

    ax.axvline(
        boundary,
        color="gray",
        linestyle="--",
        linewidth=0.8,
        alpha=0.6
    )

for level in [50, 85, 95]:

    ax.axhline(
        level,
        color="gray",
        linestyle=":",
        linewidth=0.8,
        alpha=0.6
    )

ax.set_title(
    "Cumulative Radial Frequency Energy",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel(
    "Radial frequency (cycles/pixel)"
)

ax.set_ylabel(
    "Cumulative AC energy (%)"
)

ax.set_xlim(
    0,
    maximum_radial_frequency
)

ax.set_ylim(0, 102)

ax.legend(
    title="Dataset",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

ax.grid(alpha=0.2)

sns.despine(ax=ax)

fig.tight_layout()

save_spectral_figure(
    fig,
    "004_cumulative_radial_energy"
)


# ------------------------------------------------------------
# 5. NUMERICAL SUMMARY
# ------------------------------------------------------------

radial_summary_records = []

for dataset in SPECTRAL_DATASET_ORDER:

    energy = radial_profile_df.loc[
        dataset
    ].to_numpy()

    cumulative = np.cumsum(energy)

    record = {
        "dataset": dataset,

        "peak_energy_bin": int(
            np.argmax(energy)
        ),

        "peak_frequency_cpp": float(
            radial_plot_centers[
                np.argmax(energy)
            ]
        ),

        "peak_bin_energy_pct": float(
            energy.max()
        )
    }

    for threshold in [50, 85, 95]:

        index = min(
            np.searchsorted(
                cumulative,
                threshold
            ),
            radial_bins - 1
        )

        record[
            f"mean_profile_f{threshold}_upper_cpp"
        ] = float(
            radial_plot_edges[index + 1]
        )

    radial_summary_records.append(record)

radial_profile_summary_df = pd.DataFrame(
    radial_summary_records
)

radial_profile_df.to_csv(
    SPECTRAL_VIS_DIR
    / "radial_energy_profiles.csv"
)

radial_profile_summary_df.to_csv(
    SPECTRAL_VIS_DIR
    / "radial_energy_profile_summary.csv",
    index=False
)

display(
    radial_profile_summary_df.round(4)
)

print("Radial frequency bins:", radial_bins)
print("Energy conservation: PASSED")
print("Saved figures:", len(spectral_saved_figures))
print("Radial frequency visualization completed.")

# %% Original notebook cell 280
# ============================================================
# RAW VS CONDITION-CATEGORY CENTERED CORRELATIONS
# ============================================================

assert {
    "dataset",
    "feature",
    "raw_rho",
    "centered_rho",
    "raw_status",
    "centered_status"
}.issubset(controlled.columns)

spectral_controlled_plot_df = controlled.loc[
    controlled["feature"].isin(
        EXPECTED_SPECTRAL_KEYS
    )
    & controlled["raw_status"].eq("Valid")
    & controlled["centered_status"].eq("Valid")
].copy()

assert not spectral_controlled_plot_df.empty

assert not spectral_controlled_plot_df.duplicated(
    ["dataset", "feature"]
).any()

spectral_controlled_plot_df["abs_raw"] = (
    spectral_controlled_plot_df["raw_rho"].abs()
)

spectral_controlled_plot_df["abs_centered"] = (
    spectral_controlled_plot_df["centered_rho"].abs()
)


# ------------------------------------------------------------
# 1. MATCHED FEATURE SUMMARY
# ------------------------------------------------------------

spectral_controlled_summary_df = (
    spectral_controlled_plot_df
    .groupby("dataset")
    .agg(
        valid_features=("feature", "size"),

        median_abs_raw=(
            "abs_raw", "median"
        ),

        median_abs_centered=(
            "abs_centered", "median"
        )
    )
    .reindex(SPECTRAL_DATASET_ORDER)
)

spectral_controlled_summary_df[
    "median_difference"
] = (
    spectral_controlled_summary_df[
        "median_abs_raw"
    ]
    - spectral_controlled_summary_df[
        "median_abs_centered"
    ]
)

display(
    spectral_controlled_summary_df.round(4)
)


# ------------------------------------------------------------
# 2. MEDIAN CORRELATION COMPARISON
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(12, 6)
)

spectral_controlled_summary_df[
    [
        "median_abs_raw",
        "median_abs_centered"
    ]
].rename(columns={
    "median_abs_raw": "Raw Spearman",
    "median_abs_centered": "Centered Spearman"
}).plot(
    kind="bar",
    color=["#64748b", "#0d9488"],
    width=0.72,
    ax=ax
)

ax.set_title(
    "Spectral Associations Before and After Centering",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Distortion dataset")
ax.set_ylabel("Median absolute Spearman correlation")

ax.set_ylim(0, 1)

ax.tick_params(axis="x", rotation=25)

ax.legend(title="Correlation method")

ax.grid(axis="y", alpha=0.2)

sns.despine(ax=ax)

fig.tight_layout()

save_spectral_figure(
    fig,
    "005_raw_vs_centered_spectral_correlations"
)


# ------------------------------------------------------------
# 3. FREQUENCY BAND COMPARISON
# ------------------------------------------------------------

controlled_band_df = (
    spectral_controlled_plot_df.loc[
        spectral_controlled_plot_df[
            "feature"
        ].isin(band_columns)
    ].copy()
)

controlled_band_df["frequency_band"] = (
    controlled_band_df["feature"].map(
        band_columns
    )
)

raw_band_matrix = (
    controlled_band_df.pivot(
        index="dataset",
        columns="frequency_band",
        values="raw_rho"
    )
    .reindex(
        index=SPECTRAL_DATASET_ORDER,
        columns=list(band_columns.values())
    )
)

centered_band_matrix = (
    controlled_band_df.pivot(
        index="dataset",
        columns="frequency_band",
        values="centered_rho"
    )
    .reindex(
        index=SPECTRAL_DATASET_ORDER,
        columns=list(band_columns.values())
    )
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 6),
    sharey=True
)

for ax, matrix, title in zip(
    axes,
    [raw_band_matrix, centered_band_matrix],
    [
        "Raw Spearman Correlations",
        "Condition-Category Centered Correlations"
    ]
):

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        mask=matrix.isna(),
        cbar_kws={
            "label": "Spearman correlation"
        },
        ax=ax
    )

    ax.set_title(
        title,
        fontweight="bold"
    )

    ax.set_xlabel("Frequency band")
    ax.set_ylabel("Dataset")

    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

fig.tight_layout()

save_spectral_figure(
    fig,
    "006_raw_vs_centered_frequency_bands"
)


# ------------------------------------------------------------
# 4. SAVE RESULTS
# ------------------------------------------------------------

spectral_controlled_summary_df.to_csv(
    SPECTRAL_VIS_DIR
    / "spectral_controlled_correlation_summary.csv"
)

controlled_band_df.to_csv(
    SPECTRAL_VIS_DIR
    / "controlled_frequency_band_correlations.csv",
    index=False
)

print("\nCentered frequency band correlations:")

display(
    centered_band_matrix.round(4)
)

print(
    "Valid paired spectral comparisons:",
    len(spectral_controlled_plot_df)
)

print("Saved figures:", len(spectral_saved_figures))

print(
    "Controlled spectral visualization completed."
)

# %% Original notebook cell 282
# ============================================================
# FOURIER PHASE AND ORIENTATION VISUALIZATION
# ============================================================

phase_bins = SPECTRAL_PARAMETERS["phase_bins"]
orientation_bins = SPECTRAL_PARAMETERS["orientation_bins"]

phase_columns = [
    f"spectral_phase_bin_{i:02d}"
    for i in range(phase_bins)
]

orientation_columns = [
    f"spectral_orientation_energy_{i:02d}"
    for i in range(orientation_bins)
]

required_columns = (
    phase_columns
    + orientation_columns
    + [
        "spectral_phase_entropy_normalized",
        "spectral_phase_resultant_length",
        "spectral_phase_weighted_resultant_length",
        "spectral_orientation_entropy_normalized",
        "spectral_orientation_concentration"
    ]
)

assert set(required_columns).issubset(
    spectral_analysis_df.columns
)


# ------------------------------------------------------------
# 1. DISTRIBUTION VALIDATION
# ------------------------------------------------------------

for columns in [
    phase_columns,
    orientation_columns
]:

    values = spectral_analysis_df[
        columns
    ].to_numpy(dtype=float)

    assert np.isfinite(values).all()
    assert (values >= 0).all()

    assert np.allclose(
        values.sum(axis=1),
        1.0,
        atol=1e-8
    )

print("Phase distribution validation: PASSED")
print("Orientation distribution validation: PASSED")


# ------------------------------------------------------------
# 2. FOURIER PHASE PROFILES
# ------------------------------------------------------------

phase_profile_df = (
    spectral_analysis_df
    .groupby("dataset")[phase_columns]
    .mean()
    .reindex(SPECTRAL_DATASET_ORDER)
    * 100
)

phase_edges = np.linspace(
    -180,
    180,
    phase_bins + 1
)

phase_centers = (
    phase_edges[:-1]
    + phase_edges[1:]
) / 2

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 9),
    sharex=True,
    sharey=True
)

for ax, dataset in zip(
    axes.flat,
    SPECTRAL_DATASET_ORDER
):

    values = phase_profile_df.loc[
        dataset
    ].to_numpy()

    ax.bar(
        phase_centers,
        values,
        width=360 / phase_bins * 0.9,
        color=SPECTRAL_PALETTE[dataset],
        alpha=0.85
    )

    ax.axhline(
        100 / phase_bins,
        color="black",
        linestyle="--",
        linewidth=1,
        label="Uniform reference"
    )

    ax.set_title(
        dataset,
        fontweight="bold"
    )

    ax.set_xlim(-180, 180)

    ax.set_xticks([
        -180, -90, 0, 90, 180
    ])

    ax.grid(axis="y", alpha=0.2)

    sns.despine(ax=ax)

axes.flat[0].legend(fontsize=8)

fig.suptitle(
    "Fourier Phase Distributions",
    fontsize=16,
    fontweight="bold"
)

fig.supxlabel("Fourier phase (degrees)")

fig.supylabel(
    "Mean coefficient proportion (%)"
)

fig.tight_layout(
    rect=[0.02, 0.02, 1, 0.95]
)

save_spectral_figure(
    fig,
    "007_fourier_phase_distributions"
)


# ------------------------------------------------------------
# 3. ORIENTATION ENERGY PROFILES
# ------------------------------------------------------------

orientation_profile_df = (
    spectral_analysis_df
    .groupby("dataset")[orientation_columns]
    .mean()
    .reindex(SPECTRAL_DATASET_ORDER)
    * 100
)

orientation_edges = np.linspace(
    0,
    np.pi,
    orientation_bins + 1
)

orientation_centers = (
    orientation_edges[:-1]
    + orientation_edges[1:]
) / 2

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 10),
    subplot_kw={"projection": "polar"}
)

maximum_orientation_energy = (
    orientation_profile_df
    .to_numpy()
    .max()
)

for ax, dataset in zip(
    axes.flat,
    SPECTRAL_DATASET_ORDER
):

    energy = orientation_profile_df.loc[
        dataset
    ].to_numpy()

    # Axial orientation is periodic over 180 degrees.
    # Repeat the distribution over 360 degrees
    # only for polar visualization.

    angles = np.concatenate([
        orientation_centers,
        orientation_centers + np.pi
    ])

    repeated_energy = np.tile(
        energy, 2
    )

    ax.bar(
        angles,
        repeated_energy,
        width=np.pi / orientation_bins * 0.9,
        color=SPECTRAL_PALETTE[dataset],
        alpha=0.8
    )

    ax.set_ylim(
        0,
        maximum_orientation_energy * 1.1
    )

    ax.set_title(
        dataset,
        fontweight="bold",
        pad=18
    )

    ax.grid(alpha=0.35)

fig.suptitle(
    "Axial Fourier Orientation Energy",
    fontsize=16,
    fontweight="bold"
)

fig.text(
    0.5,
    0.025,
    "Axial distributions repeated over 360 degrees "
    "for visualization; radial values are AC energy percentages.",
    ha="center",
    fontsize=10
)

fig.tight_layout(
    rect=[0, 0.05, 1, 0.94]
)

save_spectral_figure(
    fig,
    "008_orientation_energy_profiles"
)


# ------------------------------------------------------------
# 4. PHASE AND ORIENTATION SUMMARY
# ------------------------------------------------------------

phase_orientation_metrics = {

    "spectral_phase_entropy_normalized":
        "Normalized phase entropy",

    "spectral_phase_resultant_length":
        "Phase resultant length",

    "spectral_phase_weighted_resultant_length":
        "Power-weighted phase resultant",

    "spectral_orientation_entropy_normalized":
        "Normalized orientation entropy",

    "spectral_orientation_concentration":
        "Orientation concentration"
}

phase_orientation_summary_df = (
    spectral_analysis_df
    .groupby("dataset")[
        list(phase_orientation_metrics)
    ]
    .mean()
    .reindex(SPECTRAL_DATASET_ORDER)
    .rename(columns=phase_orientation_metrics)
)

assert np.isfinite(
    phase_orientation_summary_df.to_numpy()
).all()

assert (
    phase_orientation_summary_df
    .to_numpy() >= -1e-10
).all()

assert (
    phase_orientation_summary_df
    .to_numpy() <= 1 + 1e-10
).all()

display(
    phase_orientation_summary_df.round(4)
)

fig, ax = plt.subplots(
    figsize=(13, 6)
)

sns.heatmap(
    phase_orientation_summary_df,
    annot=True,
    fmt=".3f",
    cmap="viridis",
    vmin=0,
    vmax=1,
    linewidths=0.5,
    cbar_kws={
        "label": "Mean normalized feature value"
    },
    ax=ax
)

ax.set_title(
    "Phase and Orientation Feature Summary",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Spectral feature")
ax.set_ylabel("Distortion dataset")

ax.tick_params(axis="x", rotation=25)
ax.tick_params(axis="y", rotation=0)

fig.tight_layout()

save_spectral_figure(
    fig,
    "009_phase_orientation_summary"
)


# ------------------------------------------------------------
# 5. SAVE NUMERICAL RESULTS
# ------------------------------------------------------------

phase_profile_df.to_csv(
    SPECTRAL_VIS_DIR
    / "fourier_phase_profiles.csv"
)

orientation_profile_df.to_csv(
    SPECTRAL_VIS_DIR
    / "orientation_energy_profiles.csv"
)

phase_orientation_summary_df.to_csv(
    SPECTRAL_VIS_DIR
    / "phase_orientation_summary.csv"
)

print("\n" + "=" * 65)
print("PHASE AND ORIENTATION ANALYSIS COMPLETED")
print("=" * 65)

print("Phase bins:", phase_bins)
print("Orientation bins:", orientation_bins)
print("Analyzed images:", len(spectral_analysis_df))
print("Saved figures:", len(spectral_saved_figures))
print("Images reprocessed: 0")
