# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 329
# ============================================================
# SOURCE-GROUPED PAIRED BOOTSTRAP ANALYSIS
# ============================================================

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.integrate import trapezoid

boot_start = time.perf_counter()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

BOOT_DIR = PROJECT_DIR / "bootstrap_analysis"
BOOT_TABLE_DIR = BOOT_DIR / "tables"
BOOT_FIGURE_DIR = BOOT_DIR / "figures"

for directory in [
    BOOT_DIR,
    BOOT_TABLE_DIR,
    BOOT_FIGURE_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

BOOT_SEED = 42
BOOT_REPEATS = 2000
BOOT_CONFIDENCE = 0.95

BOOT_MODELS = list(FINAL_MODELS)
BOOT_METHODS = list(FINAL_METHODS)

BOOT_AGENTS = [
    ("human", "Human")
] + [
    (model, method)
    for model in BOOT_MODELS
    for method in BOOT_METHODS
]

BOOT_GRADED_DATASETS = [
    dataset
    for dataset in PSY_DATASETS
    if dataset != "power-equalisation"
]

rng = np.random.default_rng(BOOT_SEED)

# ------------------------------------------------------------
# 2. Load existing predictions
# ------------------------------------------------------------

boot_df = pd.read_parquet(
    PSY_DIR / "psychometric_image_records.parquet"
)

assert len(boot_df) == 28496
assert boot_df["split"].eq("test").all()

assert not boot_df.duplicated(
    IP_KEYS + ["agent", "method"]
).any()

boot_reference = (
    boot_df.loc[
        boot_df["agent"].eq("human")
    ]
    .sort_values(IP_KEYS)
    .reset_index(drop=True)
)

assert len(boot_reference) == 1096

boot_sources = sorted(
    boot_reference["source_id"].unique()
)

boot_n_sources = len(boot_sources)

assert boot_n_sources == 1050

source_index = {
    source: index
    for index, source in enumerate(boot_sources)
}

boot_group_indices = (
    boot_reference["source_id"]
    .map(source_index)
    .to_numpy()
)

boot_n_agents = len(BOOT_AGENTS)

# ------------------------------------------------------------
# 3. Align all human and AI observations
# ------------------------------------------------------------

boot_correct = np.zeros(
    (len(boot_reference), boot_n_agents),
    dtype=np.float64
)

boot_trials = np.zeros_like(
    boot_correct
)

for index, (agent, method) in enumerate(
    BOOT_AGENTS
):

    group = (
        boot_df.loc[
            boot_df["agent"].eq(agent)
            & boot_df["method"].eq(method)
        ]
        .sort_values(IP_KEYS)
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        group[IP_KEYS],
        boot_reference[IP_KEYS]
    )

    boot_correct[:, index] = (
        group["correct_count"].to_numpy()
    )

    boot_trials[:, index] = (
        group["trials"].to_numpy()
    )

assert (
    boot_correct <= boot_trials
).all()

assert boot_trials[:, 0].sum() == 4384

assert (
    boot_trials[:, 1:] == 1
).all()

# ------------------------------------------------------------
# 4. Source-grouped aggregation
# ------------------------------------------------------------

def aggregate_source_groups(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    result = np.zeros(
        (boot_n_sources, values.shape[1]),
        dtype=np.float64
    )

    np.add.at(
        result,
        boot_group_indices,
        values
    )

    return result


boot_group_correct = aggregate_source_groups(
    boot_correct
)

boot_group_trials = aggregate_source_groups(
    boot_trials
)

np.testing.assert_allclose(
    boot_group_correct.sum(axis=0),
    boot_correct.sum(axis=0)
)

np.testing.assert_allclose(
    boot_group_trials.sum(axis=0),
    boot_trials.sum(axis=0)
)

# ------------------------------------------------------------
# 5. Generate paired bootstrap samples
# ------------------------------------------------------------

# Each replicate samples 1050 source groups
# with replacement.

boot_weights = rng.multinomial(
    boot_n_sources,
    np.full(
        boot_n_sources,
        1 / boot_n_sources
    ),
    size=BOOT_REPEATS
).astype(np.float64)

assert boot_weights.shape == (
    BOOT_REPEATS,
    boot_n_sources
)

assert (
    boot_weights.sum(axis=1)
    == boot_n_sources
).all()

# Identical bootstrap weights are used for
# humans, all models and all methods.

# ------------------------------------------------------------
# 6. Bootstrap accuracy distributions
# ------------------------------------------------------------

boot_accuracy_samples = (
    boot_weights @ boot_group_correct
) / (
    boot_weights @ boot_group_trials
)

boot_accuracy_point = (
    boot_correct.sum(axis=0)
    / boot_trials.sum(axis=0)
)

assert np.isfinite(
    boot_accuracy_samples
).all()

assert (
    (boot_accuracy_samples >= 0)
    & (boot_accuracy_samples <= 1)
).all()

# ------------------------------------------------------------
# 7. Bootstrap condition-level accuracy
# ------------------------------------------------------------

boot_condition_samples = {}
boot_condition_points = {}

for dataset in PSY_DATASETS:

    conditions = PSY_CONDITIONS[dataset]

    for condition in conditions:

        mask = (
            boot_reference["dataset"].eq(dataset)
            & boot_reference[
                "condition_normalized"
            ].astype(str).eq(condition)
        ).to_numpy()

        assert mask.sum() > 0

        group_correct = aggregate_source_groups(
            boot_correct * mask[:, None]
        )

        group_trials = aggregate_source_groups(
            boot_trials * mask[:, None]
        )

        numerator = (
            boot_weights @ group_correct
        )

        denominator = (
            boot_weights @ group_trials
        )

        samples = np.divide(
            numerator,
            denominator,
            out=np.full_like(
                numerator,
                np.nan
            ),
            where=denominator > 0
        )

        key = (dataset, condition)

        boot_condition_samples[key] = samples

        boot_condition_points[key] = (
            boot_correct[mask].sum(axis=0)
            / boot_trials[mask].sum(axis=0)
        )

assert len(boot_condition_samples) == 41

# ------------------------------------------------------------
# 8. Bootstrap AUC distributions
# ------------------------------------------------------------

boot_auc_samples = {}
boot_auc_points = {}

for dataset in BOOT_GRADED_DATASETS:

    conditions = PSY_CONDITIONS[dataset]

    severity = np.linspace(
        0, 1, len(conditions)
    )

    curves = np.stack(
        [
            boot_condition_samples[
                (dataset, condition)
            ]
            for condition in conditions
        ],
        axis=1
    )

    point_curves = np.stack(
        [
            boot_condition_points[
                (dataset, condition)
            ]
            for condition in conditions
        ],
        axis=0
    )

    boot_auc_samples[dataset] = trapezoid(
        curves,
        x=severity,
        axis=1
    )

    boot_auc_points[dataset] = trapezoid(
        point_curves,
        x=severity,
        axis=0
    )

# Equal weight for the five graded datasets.

boot_mean_auc_samples = np.mean(
    np.stack(
        list(boot_auc_samples.values()),
        axis=0
    ),
    axis=0
)

boot_mean_auc_point = np.mean(
    np.stack(
        list(boot_auc_points.values()),
        axis=0
    ),
    axis=0
)

# ------------------------------------------------------------
# 9. Confidence interval function
# ------------------------------------------------------------

def bootstrap_ci(samples):

    samples = np.asarray(
        samples,
        dtype=np.float64
    )

    valid = samples[
        np.isfinite(samples)
    ]

    if len(valid) == 0:

        return {
            "bootstrap_mean": np.nan,
            "bootstrap_std": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "valid_repeats": 0
        }

    tail = (
        1 - BOOT_CONFIDENCE
    ) / 2

    lower, upper = np.quantile(
        valid,
        [tail, 1 - tail]
    )

    return {
        "bootstrap_mean": valid.mean(),
        "bootstrap_std": valid.std(ddof=1),
        "ci_lower": lower,
        "ci_upper": upper,
        "valid_repeats": len(valid)
    }


def interval_interpretation(lower, upper):

    if not (
        np.isfinite(lower)
        and np.isfinite(upper)
    ):
        return "Unavailable"

    if lower > 0:
        return "Positive difference"

    if upper < 0:
        return "Negative difference"

    return "Includes zero"

# ------------------------------------------------------------
# 10. Mathematical validation
# ------------------------------------------------------------

constant_test = bootstrap_ci(
    np.full(2000, 0.5)
)

assert np.isclose(
    constant_test["ci_lower"], 0.5
)

assert np.isclose(
    constant_test["ci_upper"], 0.5
)

assert interval_interpretation(
    0.01, 0.05
) == "Positive difference"

assert interval_interpretation(
    -0.05, -0.01
) == "Negative difference"

assert interval_interpretation(
    -0.01, 0.05
) == "Includes zero"

# Verify previously calculated accuracy and AUC.

for index, (agent, method) in enumerate(
    BOOT_AGENTS
):

    if agent == "human":

        expected_accuracy = final_human_accuracy

    else:

        expected_accuracy = final_summary_df.loc[
            final_summary_df["model"].eq(agent)
            & final_summary_df["method"].eq(method),
            "accuracy"
        ].iloc[0]

    np.testing.assert_allclose(
        boot_accuracy_point[index],
        expected_accuracy,
        atol=1e-10
    )

    expected_auc = psy_overall_df.loc[
        psy_overall_df["agent"].eq(agent)
        & psy_overall_df["method"].eq(method),
        "mean_auc"
    ].iloc[0]

    np.testing.assert_allclose(
        boot_mean_auc_point[index],
        expected_auc,
        atol=1e-10
    )

print("Accuracy reproduction: 26/26 PASSED")
print("AUC reproduction: 26/26 PASSED")

# ------------------------------------------------------------
# 11. Overall accuracy and AUC confidence intervals
# ------------------------------------------------------------

boot_performance_records = []

for index, (agent, method) in enumerate(
    BOOT_AGENTS
):

    for metric, point, samples in [

        (
            "accuracy",
            boot_accuracy_point[index],
            boot_accuracy_samples[:, index]
        ),

        (
            "mean_auc",
            boot_mean_auc_point[index],
            boot_mean_auc_samples[:, index]
        )
    ]:

        boot_performance_records.append({

            "agent": agent,
            "method": method,
            "metric": metric,
            "estimate": point,

            **bootstrap_ci(samples)
        })

boot_performance_df = pd.DataFrame(
    boot_performance_records
)

# ------------------------------------------------------------
# 12. Paired optimization gains
# ------------------------------------------------------------

boot_agent_index = {
    key: index
    for index, key in enumerate(BOOT_AGENTS)
}

boot_gain_records = []

for model in BOOT_MODELS:

    baseline_index = boot_agent_index[
        (model, "Baseline")
    ]

    for method in BOOT_METHODS[1:]:

        method_index = boot_agent_index[
            (model, method)
        ]

        for metric, points, samples in [

            (
                "accuracy",
                boot_accuracy_point,
                boot_accuracy_samples
            ),

            (
                "mean_auc",
                boot_mean_auc_point,
                boot_mean_auc_samples
            )
        ]:

            point_difference = (
                points[method_index]
                - points[baseline_index]
            )

            paired_difference = (
                samples[:, method_index]
                - samples[:, baseline_index]
            )

            interval = bootstrap_ci(
                paired_difference
            )

            boot_gain_records.append({

                "model": model,
                "method": method,
                "metric": metric,
                "difference": point_difference,

                **interval,

                "interpretation":
                    interval_interpretation(
                        interval["ci_lower"],
                        interval["ci_upper"]
                    )
            })

boot_gain_df = pd.DataFrame(
    boot_gain_records
)

# ------------------------------------------------------------
# 13. Paired human-AI differences
# ------------------------------------------------------------

boot_human_gap_records = []

for index, (agent, method) in enumerate(
    BOOT_AGENTS
):

    if agent == "human":
        continue

    for metric, points, samples in [

        (
            "accuracy",
            boot_accuracy_point,
            boot_accuracy_samples
        ),

        (
            "mean_auc",
            boot_mean_auc_point,
            boot_mean_auc_samples
        )
    ]:

        difference = (
            points[index] - points[0]
        )

        paired_samples = (
            samples[:, index] - samples[:, 0]
        )

        interval = bootstrap_ci(
            paired_samples
        )

        boot_human_gap_records.append({

            "model": agent,
            "method": method,
            "metric": metric,
            "difference": difference,

            **interval,

            "interpretation":
                interval_interpretation(
                    interval["ci_lower"],
                    interval["ci_upper"]
                )
        })

boot_human_gap_df = pd.DataFrame(
    boot_human_gap_records
)

# ------------------------------------------------------------
# 14. Distortion-specific AUC confidence intervals
# ------------------------------------------------------------

boot_dataset_records = []

for dataset in BOOT_GRADED_DATASETS:

    for index, (agent, method) in enumerate(
        BOOT_AGENTS
    ):

        boot_dataset_records.append({

            "agent": agent,
            "method": method,
            "dataset": dataset,

            "auc": boot_auc_points[
                dataset
            ][index],

            **bootstrap_ci(
                boot_auc_samples[
                    dataset
                ][:, index]
            )
        })

boot_dataset_df = pd.DataFrame(
    boot_dataset_records
)

# ------------------------------------------------------------
# 15. Distortion-specific hybrid gains
# ------------------------------------------------------------

boot_dataset_gain_records = []

for model in BOOT_MODELS:

    baseline_index = boot_agent_index[
        (model, "Baseline")
    ]

    hybrid_index = boot_agent_index[
        (model, "Hybrid")
    ]

    for dataset in BOOT_GRADED_DATASETS:

        points = boot_auc_points[dataset]
        samples = boot_auc_samples[dataset]

        difference = (
            points[hybrid_index]
            - points[baseline_index]
        )

        interval = bootstrap_ci(
            samples[:, hybrid_index]
            - samples[:, baseline_index]
        )

        boot_dataset_gain_records.append({

            "model": model,
            "dataset": dataset,
            "auc_difference": difference,

            **interval,

            "interpretation":
                interval_interpretation(
                    interval["ci_lower"],
                    interval["ci_upper"]
                )
        })

boot_dataset_gain_df = pd.DataFrame(
    boot_dataset_gain_records
)

# ------------------------------------------------------------
# 16. Condition-level confidence intervals
# ------------------------------------------------------------

boot_condition_records = []

for dataset in PSY_DATASETS:

    for condition in PSY_CONDITIONS[dataset]:

        key = (dataset, condition)

        for index, (agent, method) in enumerate(
            BOOT_AGENTS
        ):

            boot_condition_records.append({

                "agent": agent,
                "method": method,
                "dataset": dataset,
                "condition_normalized": condition,

                "accuracy":
                    boot_condition_points[key][index],

                **bootstrap_ci(
                    boot_condition_samples[key][:, index]
                )
            })

boot_condition_df = pd.DataFrame(
    boot_condition_records
)

# ------------------------------------------------------------
# 17. Aggregate paired hybrid gains across five models
# ------------------------------------------------------------

boot_aggregate_records = []

baseline_indices = [
    boot_agent_index[(model, "Baseline")]
    for model in BOOT_MODELS
]

hybrid_indices = [
    boot_agent_index[(model, "Hybrid")]
    for model in BOOT_MODELS
]

for metric, points, samples in [

    (
        "accuracy",
        boot_accuracy_point,
        boot_accuracy_samples
    ),

    (
        "mean_auc",
        boot_mean_auc_point,
        boot_mean_auc_samples
    )
]:

    point_difference = np.mean(
        points[hybrid_indices]
        - points[baseline_indices]
    )

    paired_difference = np.mean(
        samples[:, hybrid_indices]
        - samples[:, baseline_indices],
        axis=1
    )

    interval = bootstrap_ci(
        paired_difference
    )

    boot_aggregate_records.append({

        "metric": metric,
        "difference": point_difference,

        **interval,

        "interpretation":
            interval_interpretation(
                interval["ci_lower"],
                interval["ci_upper"]
            )
    })

boot_aggregate_df = pd.DataFrame(
    boot_aggregate_records
)

# ------------------------------------------------------------
# 18. Display main results
# ------------------------------------------------------------

print("\nOVERALL PERFORMANCE WITH 95% CI")

display(
    boot_performance_df.round(4)
)

print("\nPAIRED HYBRID GAINS")

display(
    boot_gain_df.loc[
        boot_gain_df["method"].eq("Hybrid")
    ].round(4)
)

print("\nAVERAGE HYBRID GAIN ACROSS FIVE MODELS")

display(
    boot_aggregate_df.round(4)
)

print("\nHYBRID VS HUMAN")

display(
    boot_human_gap_df.loc[
        boot_human_gap_df["method"].eq("Hybrid")
    ].round(4)
)

print("\nDISTORTION-SPECIFIC HYBRID GAINS")

display(
    boot_dataset_gain_df.round(4)
)

# ------------------------------------------------------------
# 19. Figure saving function
# ------------------------------------------------------------

boot_saved_figures = []

def save_boot_figure(fig, name):

    fig.savefig(
        BOOT_FIGURE_DIR / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        BOOT_FIGURE_DIR / f"{name}.svg",
        bbox_inches="tight"
    )

    boot_saved_figures.append(name)

    plt.show()
    plt.close(fig)

# ------------------------------------------------------------
# 20. Forest plot of paired hybrid gains
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 6)
)

for ax, metric in zip(
    axes,
    ["accuracy", "mean_auc"]
):

    group = (
        boot_gain_df.loc[
            boot_gain_df["method"].eq("Hybrid")
            & boot_gain_df["metric"].eq(metric)
        ]
        .set_index("model")
        .reindex(BOOT_MODELS)
    )

    y = np.arange(len(group))

    for i, (_, row) in enumerate(
        group.iterrows()
    ):

        color = (
            "#16a34a"
            if row["ci_lower"] > 0
            else "#dc2626"
            if row["ci_upper"] < 0
            else "#64748b"
        )

        ax.hlines(
            i,
            row["ci_lower"] * 100,
            row["ci_upper"] * 100,
            color=color,
            linewidth=2
        )

        ax.scatter(
            row["difference"] * 100,
            i,
            color=color,
            s=65,
            zorder=3
        )

    ax.axvline(
        0,
        linestyle="--",
        color="black"
    )

    ax.set_yticks(y)

    ax.set_yticklabels([
        PSY_DISPLAY_NAMES[model]
        for model in BOOT_MODELS
    ])

    ax.invert_yaxis()

    ax.set_xlabel(
        "Accuracy difference (pp)"
        if metric == "accuracy"
        else "AUC difference × 100"
    )

    ax.set_title(
        "Hybrid vs Baseline — " + metric
    )

    ax.grid(axis="x", alpha=0.2)

fig.suptitle(
    "Paired Source-Grouped Bootstrap: 95% CI"
)

fig.tight_layout()

save_boot_figure(
    fig,
    "001_hybrid_gain_confidence_intervals"
)

# ------------------------------------------------------------
# 21. Human-AI paired differences
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 6)
)

for ax, metric in zip(
    axes,
    ["accuracy", "mean_auc"]
):

    group = (
        boot_human_gap_df.loc[
            boot_human_gap_df["method"].eq("Hybrid")
            & boot_human_gap_df["metric"].eq(metric)
        ]
        .set_index("model")
        .reindex(BOOT_MODELS)
    )

    for i, (_, row) in enumerate(
        group.iterrows()
    ):

        ax.hlines(
            i,
            row["ci_lower"] * 100,
            row["ci_upper"] * 100,
            color="#2563eb",
            linewidth=2
        )

        ax.scatter(
            row["difference"] * 100,
            i,
            color="#2563eb",
            s=65
        )

    ax.axvline(
        0,
        linestyle="--",
        color="black"
    )

    ax.set_yticks(
        np.arange(len(group))
    )

    ax.set_yticklabels([
        PSY_DISPLAY_NAMES[model]
        for model in BOOT_MODELS
    ])

    ax.invert_yaxis()

    ax.set_title(
        "Hybrid AI - Human: " + metric
    )

    ax.set_xlabel("Difference × 100")
    ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

save_boot_figure(
    fig,
    "002_human_ai_confidence_intervals"
)

# ------------------------------------------------------------
# 22. Psychometric curves with confidence intervals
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

    conditions = PSY_CONDITIONS[dataset]

    x = np.linspace(
        0, 1, len(conditions)
    )

    for agent in ["human"] + BOOT_MODELS:

        method = (
            "Human"
            if agent == "human"
            else "Hybrid"
        )

        group = (
            boot_condition_df.loc[
                boot_condition_df["agent"].eq(agent)
                & boot_condition_df["method"].eq(method)
                & boot_condition_df["dataset"].eq(dataset)
            ]
            .set_index("condition_normalized")
            .reindex(conditions)
        )

        color = PSY_PALETTE[agent]

        ax.plot(
            x,
            group["accuracy"].to_numpy() * 100,
            color=color,
            marker="o",
            linewidth=2.5 if agent == "human" else 1.5,
            label=PSY_DISPLAY_NAMES[agent]
        )

        ax.fill_between(
            x,
            group["ci_lower"].to_numpy() * 100,
            group["ci_upper"].to_numpy() * 100,
            color=color,
            alpha=0.09
        )

    ax.axhline(
        PSY_CHANCE * 100,
        color="gray",
        linestyle=":"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        conditions,
        rotation=35
    )

    ax.set_title(dataset)
    ax.set_ylim(0, 103)
    ax.set_ylabel("Accuracy (%)")
    ax.grid(alpha=0.15)

handles, labels = (
    axes.flat[0].get_legend_handles_labels()
)

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=6
)

fig.suptitle(
    "Psychometric Curves with Pointwise 95% CI"
)

fig.tight_layout(
    rect=[0, 0.06, 1, 0.96]
)

save_boot_figure(
    fig,
    "003_psychometric_confidence_bands"
)

# ------------------------------------------------------------
# 23. Distortion-specific AUC gain heatmap
# ------------------------------------------------------------

gain_matrix = (
    boot_dataset_gain_df.pivot(
        index="model",
        columns="dataset",
        values="auc_difference"
    )
    .reindex(
        index=BOOT_MODELS,
        columns=BOOT_GRADED_DATASETS
    )
    * 100
)

annotation_matrix = gain_matrix.copy().astype(str)

for model in BOOT_MODELS:

    for dataset in BOOT_GRADED_DATASETS:

        row = boot_dataset_gain_df.loc[
            boot_dataset_gain_df["model"].eq(model)
            & boot_dataset_gain_df["dataset"].eq(dataset)
        ].iloc[0]

        marker = (
            "*"
            if row["ci_lower"] > 0
            or row["ci_upper"] < 0
            else ""
        )

        annotation_matrix.loc[
            model, dataset
        ] = (
            f'{row["auc_difference"] * 100:.2f}'
            + marker
        )

fig, ax = plt.subplots(
    figsize=(11, 6)
)

sns.heatmap(
    gain_matrix,
    annot=annotation_matrix,
    fmt="",
    cmap="RdBu",
    center=0,
    linewidths=0.5,
    ax=ax
)

ax.set_title(
    "Hybrid AUC Gain × 100\n"
    "* Pointwise 95% CI excludes zero"
)

ax.set_xlabel("")
ax.set_ylabel("")

fig.tight_layout()

save_boot_figure(
    fig,
    "004_distortion_specific_auc_gains"
)

# ------------------------------------------------------------
# 24. Save results
# ------------------------------------------------------------

boot_tables = {

    "001_performance_confidence_intervals":
        boot_performance_df,

    "002_paired_optimization_gains":
        boot_gain_df,

    "003_human_ai_differences":
        boot_human_gap_df,

    "004_dataset_auc_confidence_intervals":
        boot_dataset_df,

    "005_dataset_hybrid_gains":
        boot_dataset_gain_df,

    "006_condition_confidence_intervals":
        boot_condition_df,

    "007_aggregate_hybrid_gain":
        boot_aggregate_df
}

for name, frame in boot_tables.items():

    frame.to_csv(
        BOOT_TABLE_DIR / f"{name}.csv",
        index=False
    )

np.savez_compressed(
    BOOT_DIR / "bootstrap_distributions.npz",

    accuracy_samples=boot_accuracy_samples,

    mean_auc_samples=boot_mean_auc_samples,

    agents=np.asarray([
        f"{agent}|{method}"
        for agent, method in BOOT_AGENTS
    ]),

    seed=BOOT_SEED,

    repeats=BOOT_REPEATS
)

# ------------------------------------------------------------
# 25. Final integrity checks
# ------------------------------------------------------------

assert len(boot_performance_df) == 52
assert len(boot_gain_df) == 40
assert len(boot_human_gap_df) == 50
assert len(boot_dataset_df) == 130
assert len(boot_dataset_gain_df) == 25
assert len(boot_condition_df) == 1066
assert len(boot_aggregate_df) == 2

for frame in boot_tables.values():

    assert (
        frame["ci_lower"]
        <= frame["ci_upper"]
    ).all()

    assert frame[
        "valid_repeats"
    ].eq(BOOT_REPEATS).all()

print("\n" + "=" * 60)
print("BOOTSTRAP ANALYSIS COMPLETED")
print("=" * 60)

print("Test images:", len(boot_reference))
print("Source groups:", boot_n_sources)
print("Bootstrap repeats:", BOOT_REPEATS)
print("Confidence level: 95%")
print("Random seed:", BOOT_SEED)

print("Paired sampling: ENABLED")
print("Accuracy reproduction: 26/26")
print("AUC reproduction: 26/26")

print(
    "Positive hybrid gains excluding zero:",
    (
        boot_gain_df["method"].eq("Hybrid")
        & boot_gain_df["ci_lower"].gt(0)
    ).sum(),
    "/ 10"
)

print("Saved tables:", len(boot_tables))
print("Saved figures:", len(boot_saved_figures))
print("New GPU predictions: 0")
print("New model training: 0")
print("Original predictions modified: 0")

print(
    "Elapsed seconds:",
    round(
        time.perf_counter() - boot_start,
        2
    )
)
