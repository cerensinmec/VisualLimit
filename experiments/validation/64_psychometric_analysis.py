# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 327
# ============================================================
# PSYCHOMETRIC CURVES AND PERCEPTUAL ROBUSTNESS
# ============================================================

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.integrate import trapezoid

psy_start = time.perf_counter()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PSY_DIR = PROJECT_DIR / "psychometric_analysis"
PSY_TABLE_DIR = PSY_DIR / "tables"
PSY_FIGURE_DIR = PSY_DIR / "figures"

for directory in [
    PSY_DIR,
    PSY_TABLE_DIR,
    PSY_FIGURE_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

PSY_CHANCE = 1 / 16
PSY_THRESHOLD = 0.50

PSY_MODELS = list(FINAL_MODELS)

PSY_DATASETS = [
    "contrast",
    "low-pass",
    "high-pass",
    "uniform-noise",
    "phase-scrambling",
    "power-equalisation"
]

PSY_CONDITIONS = {
    "contrast": [
        "c100", "c50", "c30", "c15",
        "c10", "c05", "c03", "c01"
    ],

    "low-pass": [
        "0", "1", "3", "5",
        "7", "10", "15", "40"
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
        "0", "30", "60", "90",
        "120", "150", "180"
    ],

    "power-equalisation": [
        "0", "pow"
    ]
}

PSY_DISPLAY_NAMES = {
    "human": "Human",
    "resnet50": "ResNet50",
    "efficientnet_b0": "EfficientNet-B0",
    "convnext_tiny": "ConvNeXt-Tiny",
    "vit_b_16": "ViT-B/16",
    "swin_t": "Swin-T"
}

PSY_PALETTE = {
    "human": "#111111",
    "resnet50": "#2563eb",
    "efficientnet_b0": "#dc2626",
    "convnext_tiny": "#16a34a",
    "vit_b_16": "#9333ea",
    "swin_t": "#ea580c"
}

psy_saved_figures = []

# ------------------------------------------------------------
# 2. Load final test results
# ------------------------------------------------------------

psy_ai_df = pd.read_parquet(
    FINAL_DIR / "final_predictions.parquet"
)

psy_human_df = pd.read_parquet(
    FINAL_DIR / "human_test_reference.parquet"
)

assert len(psy_ai_df) == 27400
assert len(psy_human_df) == 1096

assert psy_ai_df["split"].eq("test").all()
assert psy_human_df["split"].eq("test").all()

assert not psy_human_df.duplicated(
    IP_KEYS
).any()

assert not psy_ai_df.duplicated(
    IP_KEYS + ["model", "method"]
).any()

assert psy_human_df["human_trials"].sum() == 4384

# ------------------------------------------------------------
# 3. Common human-AI representation
# ------------------------------------------------------------

psy_human = psy_human_df[
    IP_KEYS + ["split"]
].copy()

psy_human["agent"] = "human"
psy_human["method"] = "Human"

psy_human["trials"] = (
    psy_human_df["human_trials"]
)

psy_human["correct_count"] = (
    psy_human_df["correct_responses"]
)

psy_ai = psy_ai_df[
    IP_KEYS + ["split", "method"]
].copy()

psy_ai["agent"] = psy_ai_df["model"]

psy_ai["trials"] = 1

psy_ai["correct_count"] = (
    psy_ai_df["correct"].astype(int)
)

psy_image_df = pd.concat(
    [psy_human, psy_ai],
    ignore_index=True
)

assert len(psy_image_df) == 28496

# ------------------------------------------------------------
# 4. Normalized ordinal distortion severity
# ------------------------------------------------------------

severity_records = []

for dataset, conditions in PSY_CONDITIONS.items():

    for index, condition in enumerate(conditions):

        severity_records.append({
            "dataset": dataset,
            "condition_normalized": condition,
            "severity_index": index,
            "severity": index / (len(conditions) - 1)
        })

psy_severity_df = pd.DataFrame(
    severity_records
)

assert len(psy_severity_df) == 41

psy_image_df["condition_normalized"] = (
    psy_image_df["condition_normalized"]
    .astype(str)
)

psy_image_df = psy_image_df.merge(
    psy_severity_df,
    on=["dataset", "condition_normalized"],
    how="left",
    validate="many_to_one"
)

assert psy_image_df["severity"].notna().all(), (
    psy_image_df.loc[
        psy_image_df["severity"].isna(),
        ["dataset", "condition_normalized"]
    ].drop_duplicates()
)

# ------------------------------------------------------------
# 5. Empirical psychometric curves
# ------------------------------------------------------------

psy_curve_df = (
    psy_image_df.groupby([
        "agent",
        "method",
        "dataset",
        "condition_normalized",
        "severity_index",
        "severity"
    ])
    .agg(
        images=("correct_count", "size"),
        trials=("trials", "sum"),
        correct_responses=("correct_count", "sum")
    )
    .reset_index()
)

psy_curve_df["accuracy"] = (
    psy_curve_df["correct_responses"]
    / psy_curve_df["trials"]
)

psy_curve_df["accuracy_pct"] = (
    psy_curve_df["accuracy"] * 100
)

psy_curve_df["above_chance_pp"] = (
    psy_curve_df["accuracy"] - PSY_CHANCE
) * 100

psy_curve_df = psy_curve_df.sort_values([
    "agent",
    "method",
    "dataset",
    "severity"
]).reset_index(drop=True)

assert len(psy_curve_df) == 26 * 41

assert psy_curve_df["accuracy"].between(
    0, 1
).all()

# ------------------------------------------------------------
# 6. Empirical threshold calculation
# ------------------------------------------------------------

def psy_calculate_threshold(
    severity,
    accuracy,
    target=0.50
):

    severity = np.asarray(
        severity,
        dtype=float
    )

    accuracy = np.asarray(
        accuracy,
        dtype=float
    )

    # Threshold is already reached at the initial condition.

    if accuracy[0] <= target:

        return 0.0, "At initial condition"

    # Find the first downward crossing.

    for index in range(
        1, len(accuracy)
    ):

        previous_accuracy = accuracy[index - 1]
        current_accuracy = accuracy[index]

        if (
            previous_accuracy > target
            and current_accuracy <= target
        ):

            x0 = severity[index - 1]
            x1 = severity[index]

            threshold = x0 + (
                (target - previous_accuracy)
                / (
                    current_accuracy
                    - previous_accuracy
                )
            ) * (x1 - x0)

            return float(threshold), "Crossed"

    # No threshold was observed within the tested range.

    return np.nan, "Not reached"


# ------------------------------------------------------------
# 7. Mathematical unit tests
# ------------------------------------------------------------

test_threshold, test_status = (
    psy_calculate_threshold(
        [0, 0.5, 1],
        [0.9, 0.6, 0.4]
    )
)

assert np.isclose(
    test_threshold, 0.75
)

assert test_status == "Crossed"

test_threshold, test_status = (
    psy_calculate_threshold(
        [0, 0.5, 1],
        [0.9, 0.8, 0.7]
    )
)

assert np.isnan(test_threshold)
assert test_status == "Not reached"

test_threshold, test_status = (
    psy_calculate_threshold(
        [0, 0.5, 1],
        [0.4, 0.3, 0.2]
    )
)

assert test_threshold == 0
assert test_status == "At initial condition"

assert np.isclose(
    trapezoid(
        [0.8, 0.8, 0.8],
        x=[0, 0.5, 1]
    ),
    0.8
)

assert np.isclose(
    trapezoid(
        [1, 0.5, 0],
        x=[0, 0.5, 1]
    ),
    0.5
)

print("Mathematical unit tests: 5/5 PASSED")

# ------------------------------------------------------------
# 8. Robustness metrics
# ------------------------------------------------------------

psy_robustness_records = []

for (
    agent,
    method,
    dataset
), group in psy_curve_df.groupby([
    "agent",
    "method",
    "dataset"
]):

    group = group.sort_values(
        "severity"
    )

    x = group["severity"].to_numpy()

    y = group["accuracy"].to_numpy()

    assert np.isclose(x[0], 0)
    assert np.isclose(x[-1], 1)

    assert len(group) == len(
        PSY_CONDITIONS[dataset]
    )

    initial_accuracy = y[0]
    final_accuracy = y[-1]

    # Positive values indicate performance loss.

    accuracy_drop = (
        initial_accuracy - final_accuracy
    )

    upward_steps = int(
        (np.diff(y) > 1e-12).sum()
    )

    if dataset == "power-equalisation":

        # Binary intervention, not a graded severity series.

        auc = np.nan
        adjusted_auc = np.nan
        threshold = np.nan

        threshold_status = (
            "Binary intervention"
        )

    else:

        auc = float(
            trapezoid(y, x=x)
        )

        adjusted_auc = (
            (auc - PSY_CHANCE)
            / (1 - PSY_CHANCE)
        )

        threshold, threshold_status = (
            psy_calculate_threshold(
                x,
                y,
                target=PSY_THRESHOLD
            )
        )

    psy_robustness_records.append({

        "agent": agent,
        "method": method,
        "dataset": dataset,

        "conditions": len(group),

        "initial_accuracy": initial_accuracy,
        "final_accuracy": final_accuracy,

        "accuracy_drop_pp":
            accuracy_drop * 100,

        "auc": auc,

        "chance_adjusted_auc":
            adjusted_auc,

        "threshold_50": threshold,

        "threshold_status":
            threshold_status,

        "upward_steps": upward_steps,

        "minimum_accuracy":
            y.min(),

        "maximum_accuracy":
            y.max()
    })

psy_robustness_df = pd.DataFrame(
    psy_robustness_records
)

assert len(psy_robustness_df) == 26 * 6

assert psy_robustness_df[
    "auc"
].dropna().between(0, 1).all()

assert psy_robustness_df[
    "threshold_50"
].dropna().between(0, 1).all()

# ------------------------------------------------------------
# 9. Human-AI condition-level differences
# ------------------------------------------------------------

psy_human_reference = (
    psy_curve_df.loc[
        psy_curve_df["agent"].eq("human"),
        [
            "dataset",
            "condition_normalized",
            "accuracy"
        ]
    ]
    .rename(columns={
        "accuracy": "human_accuracy"
    })
)

psy_human_gap_df = (
    psy_curve_df.loc[
        psy_curve_df["agent"].ne("human")
    ]
    .merge(
        psy_human_reference,
        on=[
            "dataset",
            "condition_normalized"
        ],
        how="left",
        validate="many_to_one"
    )
)

psy_human_gap_df["human_difference_pp"] = (
    psy_human_gap_df["accuracy"]
    - psy_human_gap_df["human_accuracy"]
) * 100

psy_human_gap_df["outcome"] = np.select(
    [
        psy_human_gap_df[
            "human_difference_pp"
        ].gt(1e-10),

        psy_human_gap_df[
            "human_difference_pp"
        ].lt(-1e-10)
    ],
    [
        "AI higher",
        "Human higher"
    ],
    default="Equal"
)

# ------------------------------------------------------------
# 10. Human-AI robustness comparison
# ------------------------------------------------------------

psy_human_robustness = (
    psy_robustness_df.loc[
        psy_robustness_df["agent"].eq("human"),
        [
            "dataset",
            "auc",
            "threshold_50",
            "threshold_status"
        ]
    ]
    .rename(columns={
        "auc": "human_auc",
        "threshold_50": "human_threshold_50",
        "threshold_status":
            "human_threshold_status"
    })
)

psy_robustness_gap_df = (
    psy_robustness_df.loc[
        psy_robustness_df["agent"].ne("human")
    ]
    .merge(
        psy_human_robustness,
        on="dataset",
        how="left",
        validate="many_to_one"
    )
)

psy_robustness_gap_df["auc_difference"] = (
    psy_robustness_gap_df["auc"]
    - psy_robustness_gap_df["human_auc"]
)

# Compare numeric thresholds only when both
# downward crossings were observed.

valid_thresholds = (
    psy_robustness_gap_df[
        "threshold_status"
    ].eq("Crossed")

    & psy_robustness_gap_df[
        "human_threshold_status"
    ].eq("Crossed")
)

psy_robustness_gap_df[
    "threshold_difference"
] = np.where(
    valid_thresholds,

    psy_robustness_gap_df["threshold_50"]
    - psy_robustness_gap_df["human_threshold_50"],

    np.nan
)

# ------------------------------------------------------------
# 11. Baseline versus hybrid robustness
# ------------------------------------------------------------

psy_baseline = (
    psy_robustness_df.loc[
        psy_robustness_df["method"].eq("Baseline"),
        [
            "agent",
            "dataset",
            "auc",
            "accuracy_drop_pp",
            "final_accuracy"
        ]
    ]
    .rename(columns={
        "auc": "baseline_auc",
        "accuracy_drop_pp": "baseline_drop_pp",
        "final_accuracy": "baseline_final_accuracy"
    })
)

psy_hybrid_gain_df = (
    psy_robustness_df.loc[
        psy_robustness_df["method"].eq("Hybrid")
    ]
    .merge(
        psy_baseline,
        on=["agent", "dataset"],
        how="left",
        validate="one_to_one"
    )
)

psy_hybrid_gain_df["auc_gain"] = (
    psy_hybrid_gain_df["auc"]
    - psy_hybrid_gain_df["baseline_auc"]
)

psy_hybrid_gain_df["drop_reduction_pp"] = (
    psy_hybrid_gain_df["baseline_drop_pp"]
    - psy_hybrid_gain_df["accuracy_drop_pp"]
)

psy_hybrid_gain_df["severe_condition_gain_pp"] = (
    psy_hybrid_gain_df["final_accuracy"]
    - psy_hybrid_gain_df["baseline_final_accuracy"]
) * 100

# ------------------------------------------------------------
# 12. Overall robustness across graded datasets
# ------------------------------------------------------------

psy_overall_df = (
    psy_robustness_df.loc[
        psy_robustness_df["dataset"].ne(
            "power-equalisation"
        )
    ]
    .groupby([
        "agent",
        "method"
    ])
    .agg(
        datasets=("dataset", "nunique"),
        mean_auc=("auc", "mean"),
        mean_accuracy_drop_pp=(
            "accuracy_drop_pp", "mean"
        ),
        mean_final_accuracy=(
            "final_accuracy", "mean"
        ),
        total_upward_steps=(
            "upward_steps", "sum"
        )
    )
    .reset_index()
)

assert psy_overall_df["datasets"].eq(5).all()

# ------------------------------------------------------------
# 13. Display main results
# ------------------------------------------------------------

print("\nOVERALL PERCEPTUAL ROBUSTNESS")

display(
    psy_overall_df.sort_values(
        "mean_auc",
        ascending=False
    ).round(4)
)

print("\nHUMAN AND BASELINE AUC")

display(
    psy_robustness_df.loc[
        psy_robustness_df["method"].isin([
            "Human", "Baseline"
        ])
    ]
    .pivot(
        index="agent",
        columns="dataset",
        values="auc"
    )
    .reindex(
        index=["human"] + PSY_MODELS,
        columns=PSY_DATASETS[:-1]
    )
    .round(4)
)

print("\n50% RECOGNITION THRESHOLDS")

display(
    psy_robustness_df.loc[
        psy_robustness_df["method"].isin([
            "Human",
            "Baseline",
            "Hybrid"
        ]),
        [
            "agent",
            "method",
            "dataset",
            "threshold_50",
            "threshold_status",
            "upward_steps"
        ]
    ].round(4)
)

print("\nHYBRID ROBUSTNESS GAINS")

display(
    psy_hybrid_gain_df[
        [
            "agent",
            "dataset",
            "baseline_auc",
            "auc",
            "auc_gain",
            "severe_condition_gain_pp"
        ]
    ].round(4)
)

# ------------------------------------------------------------
# 14. Figure saving function
# ------------------------------------------------------------

def save_psy_figure(fig, name):

    fig.savefig(
        PSY_FIGURE_DIR / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        PSY_FIGURE_DIR / f"{name}.svg",
        bbox_inches="tight"
    )

    psy_saved_figures.append(name)

    plt.show()
    plt.close(fig)

# ------------------------------------------------------------
# 15. Human versus original models
# ------------------------------------------------------------

fig, axes = plt.subplots(
    2, 3,
    figsize=(19, 11),
    sharey=True
)

for ax, dataset in zip(
    axes.flat,
    PSY_DATASETS
):

    for agent in ["human"] + PSY_MODELS:

        method = (
            "Human"
            if agent == "human"
            else "Baseline"
        )

        group = psy_curve_df.loc[
            psy_curve_df["agent"].eq(agent)
            & psy_curve_df["method"].eq(method)
            & psy_curve_df["dataset"].eq(dataset)
        ].sort_values("severity")

        ax.plot(
            group["severity"],
            group["accuracy_pct"],
            marker="o",
            markersize=5,
            linewidth=3 if agent == "human" else 1.7,
            color=PSY_PALETTE[agent],
            label=PSY_DISPLAY_NAMES[agent]
        )

    ax.axhline(
        PSY_CHANCE * 100,
        color="gray",
        linestyle=":",
        label="Chance"
    )

    ax.axhline(
        50,
        color="gray",
        linestyle="--",
        alpha=0.5
    )

    conditions = PSY_CONDITIONS[dataset]

    ax.set_xticks(
        np.linspace(0, 1, len(conditions))
    )

    ax.set_xticklabels(
        conditions,
        rotation=35
    )

    ax.set_title(dataset)
    ax.set_ylim(0, 103)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Experimental condition")
    ax.grid(alpha=0.15)

handles, labels = axes.flat[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=7
)

fig.suptitle(
    "Human-AI Empirical Psychometric Curves",
    fontsize=17
)

fig.tight_layout(
    rect=[0, 0.06, 1, 0.96]
)

save_psy_figure(
    fig,
    "001_human_ai_psychometric_curves"
)

# ------------------------------------------------------------
# 16. Human versus hybrid models
# ------------------------------------------------------------

fig, axes = plt.subplots(
    2, 3,
    figsize=(19, 11),
    sharey=True
)

for ax, dataset in zip(
    axes.flat,
    PSY_DATASETS
):

    for agent in ["human"] + PSY_MODELS:

        method = (
            "Human"
            if agent == "human"
            else "Hybrid"
        )

        group = psy_curve_df.loc[
            psy_curve_df["agent"].eq(agent)
            & psy_curve_df["method"].eq(method)
            & psy_curve_df["dataset"].eq(dataset)
        ].sort_values("severity")

        ax.plot(
            group["severity"],
            group["accuracy_pct"],
            marker="o",
            markersize=5,
            linewidth=3 if agent == "human" else 1.7,
            color=PSY_PALETTE[agent],
            label=PSY_DISPLAY_NAMES[agent]
        )

    ax.axhline(
        PSY_CHANCE * 100,
        color="gray",
        linestyle=":",
        label="Chance"
    )

    ax.axhline(
        50,
        color="gray",
        linestyle="--",
        alpha=0.5
    )

    conditions = PSY_CONDITIONS[dataset]

    ax.set_xticks(
        np.linspace(0, 1, len(conditions))
    )

    ax.set_xticklabels(
        conditions,
        rotation=35
    )

    ax.set_title(dataset)
    ax.set_ylim(0, 103)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Experimental condition")
    ax.grid(alpha=0.15)

handles, labels = axes.flat[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=7
)

fig.suptitle(
    "Human-AI Psychometric Curves After Hybrid Optimization",
    fontsize=17
)

fig.tight_layout(
    rect=[0, 0.06, 1, 0.96]
)

save_psy_figure(
    fig,
    "002_hybrid_psychometric_curves"
)

# ------------------------------------------------------------
# 17. AUC comparison
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(17, 6)
)

for ax, method in zip(
    axes,
    ["Baseline", "Hybrid"]
):

    matrix = (
        psy_robustness_df.loc[
            psy_robustness_df["method"].isin([
                "Human", method
            ])
        ]
        .pivot(
            index="agent",
            columns="dataset",
            values="auc"
        )
        .reindex(
            index=["human"] + PSY_MODELS,
            columns=PSY_DATASETS[:-1]
        )
    )

    matrix.index = [
        PSY_DISPLAY_NAMES[agent]
        for agent in matrix.index
    ]

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(method + " Robustness AUC")
    ax.set_xlabel("")
    ax.set_ylabel("")

fig.tight_layout()

save_psy_figure(
    fig,
    "003_robustness_auc_comparison"
)

# ------------------------------------------------------------
# 18. Hybrid improvement by distortion type
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(17, 6)
)

for ax, metric, title, columns in [

    (
        axes[0],
        "auc_gain",
        "Hybrid AUC Gain",
        PSY_DATASETS[:-1]
    ),

    (
        axes[1],
        "severe_condition_gain_pp",
        "Most Distorted Condition Accuracy Gain (pp)",
        PSY_DATASETS
    )
]:

    matrix = (
        psy_hybrid_gain_df.pivot(
            index="agent",
            columns="dataset",
            values=metric
        )
        .reindex(
            index=PSY_MODELS,
            columns=columns
        )
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f" if metric == "auc_gain" else ".2f",
        cmap="RdBu",
        center=0,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("")

fig.tight_layout()

save_psy_figure(
    fig,
    "004_hybrid_robustness_gain"
)

# ------------------------------------------------------------
# 19. Human-AI accuracy gap
# ------------------------------------------------------------

fig, axes = plt.subplots(
    2, 3,
    figsize=(20, 10)
)

for ax, dataset in zip(
    axes.flat,
    PSY_DATASETS
):

    matrix = (
        psy_human_gap_df.loc[
            psy_human_gap_df["method"].eq("Hybrid")
            & psy_human_gap_df["dataset"].eq(dataset)
        ]
        .pivot(
            index="agent",
            columns="condition_normalized",
            values="human_difference_pp"
        )
        .reindex(
            index=PSY_MODELS,
            columns=PSY_CONDITIONS[dataset]
        )
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".1f",
        cmap="RdBu",
        center=0,
        vmin=-100,
        vmax=100,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(dataset)
    ax.set_xlabel("Condition")
    ax.set_ylabel("")

fig.suptitle(
    "Hybrid AI - Human Accuracy Difference (pp)",
    fontsize=16
)

fig.tight_layout()

save_psy_figure(
    fig,
    "005_human_ai_perceptual_gap"
)

# ------------------------------------------------------------
# 20. Save results
# ------------------------------------------------------------

psy_tables = {

    "001_condition_severity":
        psy_severity_df,

    "002_psychometric_curves":
        psy_curve_df,

    "003_robustness_metrics":
        psy_robustness_df,

    "004_human_ai_condition_gap":
        psy_human_gap_df,

    "005_human_ai_robustness_gap":
        psy_robustness_gap_df,

    "006_hybrid_robustness_gain":
        psy_hybrid_gain_df,

    "007_overall_robustness":
        psy_overall_df
}

for name, frame in psy_tables.items():

    frame.to_csv(
        PSY_TABLE_DIR / f"{name}.csv",
        index=False
    )

psy_image_df.to_parquet(
    PSY_DIR / "psychometric_image_records.parquet",
    index=False
)

# ------------------------------------------------------------
# 21. Final integrity checks
# ------------------------------------------------------------

assert len(psy_human_gap_df) == 25 * 41

assert len(psy_hybrid_gain_df) == 5 * 6

assert len(psy_overall_df) == 26

assert len(psy_saved_figures) == 5

assert psy_robustness_df.loc[
    psy_robustness_df["dataset"].eq(
        "power-equalisation"
    ),
    "auc"
].isna().all()

assert psy_image_df["split"].eq("test").all()

print("\n" + "=" * 60)
print("PSYCHOMETRIC ANALYSIS COMPLETED")
print("=" * 60)

print("Test images:", len(psy_human_df))
print("AI models:", len(PSY_MODELS))
print("AI methods:", len(FINAL_METHODS))
print("Distortion datasets:", len(PSY_DATASETS))
print("Experimental conditions:", len(psy_severity_df))

print(
    "Psychometric curve points:",
    len(psy_curve_df)
)

print(
    "Robustness metric records:",
    len(psy_robustness_df)
)

print(
    "Observed 50% threshold crossings:",
    psy_robustness_df[
        "threshold_status"
    ].eq("Crossed").sum()
)

print("Mathematical unit tests: 5/5")
print("Saved tables:", len(psy_tables))
print("Saved figures:", len(psy_saved_figures))
print("New GPU predictions: 0")
print("New model training: 0")
print("Original predictions modified: 0")

print(
    "Elapsed seconds:",
    round(
        time.perf_counter() - psy_start,
        2
    )
)
