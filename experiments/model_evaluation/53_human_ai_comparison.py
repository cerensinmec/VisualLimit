# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 304
# ============================================================
# HUMAN AND AI PERFORMANCE COMPARISON
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)

from pathlib import Path

# ------------------------------------------------------------
# 1. ANALYSIS ENVIRONMENT
# ------------------------------------------------------------

COMPARISON_DIR = PROJECT_DIR / "human_ai_comparison"

COMPARISON_TABLE_DIR = COMPARISON_DIR / "tables"
COMPARISON_FIGURE_DIR = COMPARISON_DIR / "figures"

for directory in [
    COMPARISON_TABLE_DIR,
    COMPARISON_FIGURE_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

MODEL_DISPLAY_NAMES = {

    "human": "Human",

    "resnet50": "ResNet-50",

    "efficientnet_b0": "EfficientNet-B0",

    "convnext_tiny": "ConvNeXt-Tiny",

    "vit_b_16": "ViT-B/16",

    "swin_t": "Swin-Tiny"
}

COMPARISON_ORDER = [
    "human",
    "resnet50",
    "efficientnet_b0",
    "convnext_tiny",
    "vit_b_16",
    "swin_t"
]

COMPARISON_DATASET_ORDER = [

    "contrast",

    "low-pass",

    "high-pass",

    "uniform-noise",

    "phase-scrambling",

    "power-equalisation"
]

COMPARISON_PALETTE = {

    "human": "#222222",

    "resnet50": "#0072B2",

    "efficientnet_b0": "#E69F00",

    "convnext_tiny": "#009E73",

    "vit_b_16": "#CC79A7",

    "swin_t": "#D55E00"
}

comparison_saved_figures = []

# ------------------------------------------------------------
# 2. LOAD AND VALIDATE BENCHMARK RESULTS
# ------------------------------------------------------------

ai_full_predictions_df = pd.read_parquet(

    AI_PREDICTION_DIR
    / "all_model_predictions.parquet"
)

assert len(ai_full_predictions_df) == 36800

assert len(ai_split_df) == 7360

assert not ai_full_predictions_df.duplicated(
    IP_KEYS + ["model"]
).any()

assert set(
    ai_full_predictions_df["model"]
) == set(AI_MODEL_CONFIGS)

assert (

    ai_full_predictions_df
    .groupby(IP_KEYS)
    .size()
    .eq(5)
    .all()
)

assert (

    ai_full_predictions_df["correct"]

    ==

    (
        ai_full_predictions_df["true_category"]

        ==

        ai_full_predictions_df["predicted_category"]
    ).astype(int)

).all()

assert ai_split_df["human_trials"].eq(4).all()

assert ai_split_df["correct_responses"].sum() == 17069

assert ai_split_df["human_trials"].sum() == 29440

assert np.allclose(

    ai_split_df["human_accuracy"],

    ai_split_df["correct_responses"]
    / ai_split_df["human_trials"]
)

# ------------------------------------------------------------
# 3. CREATE COMMON EVALUATION TABLE
# ------------------------------------------------------------

human_comparison_df = ai_split_df[

    IP_KEYS + [
        "split",
        "human_trials",
        "correct_responses"
    ]

].copy()

human_comparison_df["agent"] = "human"

human_comparison_df["trials"] = (
    human_comparison_df["human_trials"]
)

human_comparison_df["correct_count"] = (
    human_comparison_df["correct_responses"]
)

human_comparison_df["image_accuracy"] = (

    human_comparison_df["correct_count"]

    / human_comparison_df["trials"]
)

ai_comparison_df = ai_full_predictions_df[

    IP_KEYS + [
        "split",
        "model",
        "correct"
    ]

].copy()

ai_comparison_df["agent"] = (
    ai_comparison_df["model"]
)

ai_comparison_df["trials"] = 1

ai_comparison_df["correct_count"] = (
    ai_comparison_df["correct"]
)

ai_comparison_df["image_accuracy"] = (
    ai_comparison_df["correct"].astype(float)
)

comparison_columns = IP_KEYS + [

    "split",

    "agent",

    "trials",

    "correct_count",

    "image_accuracy"
]

human_ai_df = pd.concat(

    [

        human_comparison_df[
            comparison_columns
        ],

        ai_comparison_df[
            comparison_columns
        ]
    ],

    ignore_index=True
)

assert len(human_ai_df) == 44160

assert not human_ai_df.duplicated(
    IP_KEYS + ["agent"]
).any()

assert (

    human_ai_df
    .groupby(IP_KEYS)
    .size()
    .eq(6)
    .all()
)

# Verify that all agents evaluated identical images.

reference_keys = (

    ai_split_df[IP_KEYS + ["split"]]

    .sort_values(IP_KEYS)

    .reset_index(drop=True)
)

for agent, group in human_ai_df.groupby("agent"):

    agent_keys = (

        group[IP_KEYS + ["split"]]

        .sort_values(IP_KEYS)

        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(

        reference_keys,

        agent_keys,

        check_dtype=False
    )

# ------------------------------------------------------------
# 4. COMMON ACCURACY AGGREGATION FUNCTION
# ------------------------------------------------------------

def summarize_agent_accuracy(frame, group_columns):

    result = (

        frame.groupby(

            group_columns,

            observed=True,

            dropna=False
        )

        .agg(

            images=("image_accuracy", "size"),

            trials=("trials", "sum"),

            correct_responses=("correct_count", "sum"),

            mean_image_accuracy=("image_accuracy", "mean")
        )

        .reset_index()
    )

    result["accuracy"] = (

        result["correct_responses"]

        / result["trials"]
    )

    result["accuracy_pct"] = (

        result["accuracy"] * 100
    )

    result["above_chance_pp"] = (

        result["accuracy_pct"]

        - AI_CHANCE_LEVEL * 100
    )

    assert result["accuracy"].between(
        0, 1
    ).all()

    return result


# ------------------------------------------------------------
# 5. GENERAL PERFORMANCE
# ------------------------------------------------------------

human_ai_global_df = summarize_agent_accuracy(

    human_ai_df,

    ["agent"]
)

human_global_accuracy = float(

    human_ai_global_df.loc[

        human_ai_global_df["agent"].eq("human"),

        "accuracy_pct"

    ].iloc[0]
)

human_ai_global_df["human_difference_pp"] = (

    human_ai_global_df["accuracy_pct"]

    - human_global_accuracy
)

human_ai_global_df["display_name"] = (

    human_ai_global_df["agent"]

    .map(MODEL_DISPLAY_NAMES)
)

human_ai_global_df = (

    human_ai_global_df

    .sort_values(

        "accuracy_pct",

        ascending=False
    )

    .reset_index(drop=True)
)

assert np.isclose(

    human_global_accuracy,

    17069 / 29440 * 100
)

# ------------------------------------------------------------
# 6. DATASET-LEVEL PERFORMANCE
# ------------------------------------------------------------

human_ai_dataset_df = summarize_agent_accuracy(

    human_ai_df,

    ["dataset", "agent"]
)

human_dataset_reference = (

    human_ai_dataset_df.loc[

        human_ai_dataset_df["agent"].eq("human"),

        ["dataset", "accuracy_pct"]
    ]

    .rename(columns={

        "accuracy_pct": "human_accuracy_pct"
    })
)

human_ai_dataset_df = human_ai_dataset_df.merge(

    human_dataset_reference,

    on="dataset",

    how="left",

    validate="many_to_one"
)

human_ai_dataset_df["human_difference_pp"] = (

    human_ai_dataset_df["accuracy_pct"]

    - human_ai_dataset_df["human_accuracy_pct"]
)

assert len(human_ai_dataset_df) == 36

# ------------------------------------------------------------
# 7. CONDITION-LEVEL PERFORMANCE
# ------------------------------------------------------------

human_ai_condition_df = summarize_agent_accuracy(

    human_ai_df,

    [
        "dataset",
        "condition_normalized",
        "agent"
    ]
)

human_condition_reference = (

    human_ai_condition_df.loc[

        human_ai_condition_df["agent"].eq("human"),

        [
            "dataset",
            "condition_normalized",
            "accuracy_pct"
        ]
    ]

    .rename(columns={

        "accuracy_pct": "human_accuracy_pct"
    })
)

human_ai_condition_df = (

    human_ai_condition_df.merge(

        human_condition_reference,

        on=[
            "dataset",
            "condition_normalized"
        ],

        how="left",

        validate="many_to_one"
    )
)

human_ai_condition_df["human_difference_pp"] = (

    human_ai_condition_df["accuracy_pct"]

    - human_ai_condition_df["human_accuracy_pct"]
)

assert len(human_ai_condition_df) == 41 * 6

# ------------------------------------------------------------
# 8. CATEGORY-LEVEL PERFORMANCE
# ------------------------------------------------------------

human_ai_category_df = summarize_agent_accuracy(

    human_ai_df,

    ["category", "agent"]
)

human_category_reference = (

    human_ai_category_df.loc[

        human_ai_category_df["agent"].eq("human"),

        ["category", "accuracy_pct"]
    ]

    .rename(columns={

        "accuracy_pct": "human_accuracy_pct"
    })
)

human_ai_category_df = human_ai_category_df.merge(

    human_category_reference,

    on="category",

    how="left",

    validate="many_to_one"
)

human_ai_category_df["human_difference_pp"] = (

    human_ai_category_df["accuracy_pct"]

    - human_ai_category_df["human_accuracy_pct"]
)

assert len(human_ai_category_df) == 16 * 6

# ------------------------------------------------------------
# 9. DATASET AND CATEGORY PERFORMANCE
# ------------------------------------------------------------

human_ai_dataset_category_df = summarize_agent_accuracy(

    human_ai_df,

    ["dataset", "category", "agent"]
)

# ------------------------------------------------------------
# 10. SPLIT-LEVEL PERFORMANCE
# ------------------------------------------------------------

human_ai_split_df = summarize_agent_accuracy(

    human_ai_df,

    ["split", "agent"]
)

assert len(human_ai_split_df) == 18

# ------------------------------------------------------------
# 11. AI CLASSIFICATION METRICS
# ------------------------------------------------------------

classification_records = []

for model_name, group in (

    ai_full_predictions_df.groupby("model")
):

    y_true = group["true_category"]

    y_pred = group["predicted_category"]

    classification_records.append({

        "model": model_name,

        "images": len(group),

        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "macro_precision": precision_score(

            y_true,

            y_pred,

            labels=AI_CATEGORY_ORDER,

            average="macro",

            zero_division=0
        ),

        "macro_recall": recall_score(

            y_true,

            y_pred,

            labels=AI_CATEGORY_ORDER,

            average="macro",

            zero_division=0
        ),

        "macro_f1": f1_score(

            y_true,

            y_pred,

            labels=AI_CATEGORY_ORDER,

            average="macro",

            zero_division=0
        ),

        "weighted_f1": f1_score(

            y_true,

            y_pred,

            labels=AI_CATEGORY_ORDER,

            average="weighted",

            zero_division=0
        )
    })

ai_classification_metrics_df = pd.DataFrame(
    classification_records
)

assert len(ai_classification_metrics_df) == 5

# ------------------------------------------------------------
# 12. SAVE ALL COMPARISON TABLES
# ------------------------------------------------------------

comparison_tables = {

    "001_global_performance":
        human_ai_global_df,

    "002_dataset_performance":
        human_ai_dataset_df,

    "003_condition_performance":
        human_ai_condition_df,

    "004_category_performance":
        human_ai_category_df,

    "005_dataset_category_performance":
        human_ai_dataset_category_df,

    "006_split_performance":
        human_ai_split_df,

    "007_ai_classification_metrics":
        ai_classification_metrics_df
}

for name, dataframe in comparison_tables.items():

    dataframe.to_csv(

        COMPARISON_TABLE_DIR / f"{name}.csv",

        index=False
    )

human_ai_df.to_parquet(

    COMPARISON_TABLE_DIR
    / "human_ai_image_level_comparison.parquet",

    index=False
)

# ------------------------------------------------------------
# 13. FIGURE SAVE FUNCTION
# ------------------------------------------------------------

def save_comparison_figure(fig, filename):

    fig.tight_layout()

    for extension in ["png", "svg"]:

        path = (

            COMPARISON_FIGURE_DIR

            / f"{filename}.{extension}"
        )

        fig.savefig(

            path,

            dpi=300,

            bbox_inches="tight",

            facecolor="white"
        )

        assert path.is_file()

    if filename not in comparison_saved_figures:

        comparison_saved_figures.append(
            filename
        )

    plt.show()

    plt.close(fig)

# ------------------------------------------------------------
# 14. GLOBAL ACCURACY VISUALIZATION
# ------------------------------------------------------------

plot_df = human_ai_global_df.sort_values(
    "accuracy_pct"
)

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.barh(

    plot_df["display_name"],

    plot_df["accuracy_pct"],

    color=[

        COMPARISON_PALETTE[agent]

        for agent in plot_df["agent"]
    ]
)

ax.bar_label(

    bars,

    fmt="%.2f%%",

    padding=4
)

ax.axvline(

    AI_CHANCE_LEVEL * 100,

    color="gray",

    linestyle="--",

    label="Chance level (6.25%)"
)

ax.set_xlim(0, 100)

ax.set_xlabel("Accuracy (%)")

ax.set_title(
    "Overall Human and AI Recognition Accuracy"
)

ax.legend(loc="lower right")

ax.grid(axis="x", alpha=0.2)

save_comparison_figure(

    fig,

    "001_global_human_ai_accuracy"
)

# ------------------------------------------------------------
# 15. DATASET-LEVEL ACCURACY HEATMAP
# ------------------------------------------------------------

dataset_accuracy_matrix = (

    human_ai_dataset_df.pivot(

        index="dataset",

        columns="agent",

        values="accuracy_pct"
    )

    .reindex(

        index=COMPARISON_DATASET_ORDER,

        columns=COMPARISON_ORDER
    )

    .rename(columns=MODEL_DISPLAY_NAMES)
)

assert dataset_accuracy_matrix.notna().all().all()

fig, ax = plt.subplots(figsize=(12, 6))

sns.heatmap(

    dataset_accuracy_matrix,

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
    "Recognition Accuracy by Visual Distortion"
)

ax.set_xlabel("Decision Maker")

ax.set_ylabel("Distortion Type")

plt.setp(

    ax.get_xticklabels(),

    rotation=25,

    ha="right"
)

save_comparison_figure(

    fig,

    "002_dataset_accuracy_heatmap"
)

# ------------------------------------------------------------
# 16. HUMAN-AI PERFORMANCE GAP
# ------------------------------------------------------------

dataset_gap_matrix = (

    human_ai_dataset_df.loc[

        human_ai_dataset_df["agent"].ne("human")
    ]

    .pivot(

        index="dataset",

        columns="agent",

        values="human_difference_pp"
    )

    .reindex(

        index=COMPARISON_DATASET_ORDER,

        columns=COMPARISON_ORDER[1:]
    )

    .rename(columns=MODEL_DISPLAY_NAMES)
)

gap_limit = max(

    1.0,

    float(

        np.abs(
            dataset_gap_matrix.to_numpy()
        ).max()
    )
)

fig, ax = plt.subplots(figsize=(11, 6))

sns.heatmap(

    dataset_gap_matrix,

    annot=True,

    fmt="+.2f",

    cmap="RdBu",

    center=0,

    vmin=-gap_limit,

    vmax=gap_limit,

    linewidths=0.5,

    cbar_kws={

        "label": "AI minus human (percentage points)"
    },

    ax=ax
)

ax.set_title(
    "Human-AI Performance Gap by Distortion"
)

ax.set_xlabel("AI Model")

ax.set_ylabel("Distortion Type")

plt.setp(

    ax.get_xticklabels(),

    rotation=25,

    ha="right"
)

save_comparison_figure(

    fig,

    "003_dataset_human_ai_gap"
)

# ------------------------------------------------------------
# 17. CATEGORY-LEVEL ACCURACY HEATMAP
# ------------------------------------------------------------

category_accuracy_matrix = (

    human_ai_category_df.pivot(

        index="category",

        columns="agent",

        values="accuracy_pct"
    )

    .reindex(

        index=AI_CATEGORY_ORDER,

        columns=COMPARISON_ORDER
    )

    .rename(columns=MODEL_DISPLAY_NAMES)
)

fig, ax = plt.subplots(figsize=(11, 10))

sns.heatmap(

    category_accuracy_matrix,

    annot=True,

    fmt=".1f",

    cmap="YlGnBu",

    vmin=0,

    vmax=100,

    linewidths=0.5,

    cbar_kws={"label": "Accuracy (%)"},

    ax=ax
)

ax.set_title(
    "Human and AI Accuracy by Object Category"
)

ax.set_xlabel("Decision Maker")

ax.set_ylabel("Object Category")

plt.setp(

    ax.get_xticklabels(),

    rotation=25,

    ha="right"
)

save_comparison_figure(

    fig,

    "004_category_accuracy_heatmap"
)

# ------------------------------------------------------------
# 18. FINAL RESULTS
# ------------------------------------------------------------

print("\nGLOBAL PERFORMANCE")

display(

    human_ai_global_df[[

        "display_name",

        "images",

        "trials",

        "correct_responses",

        "accuracy_pct",

        "human_difference_pp"

    ]].round(4)
)

print("\nDATASET PERFORMANCE (%)")

display(
    dataset_accuracy_matrix.round(2)
)

print("\nHUMAN-AI DIFFERENCE (PP)")

display(
    dataset_gap_matrix.round(2)
)

print("\nAI CLASSIFICATION METRICS")

display(
    ai_classification_metrics_df.round(4)
)

print("\n" + "=" * 65)

print("HUMAN-AI COMPARISON SUMMARY")

print("=" * 65)

print("Unique images:", len(ai_split_df))

print("Human responses:", 29440)

print("AI predictions:", 36800)

print("Decision makers:", human_ai_df["agent"].nunique())

print("Image-level comparison rows:", len(human_ai_df))

print("Dataset comparisons:", len(human_ai_dataset_df))

print("Condition comparisons:", len(human_ai_condition_df))

print("Category comparisons:", len(human_ai_category_df))

print("Saved summary tables:", len(comparison_tables))

print("Saved figures:", len(comparison_saved_figures))

print("Image identity validation: PASSED")

print("Accuracy validation: PASSED")

print("Additional model inference: 0")

print("\nHUMAN-AI PERFORMANCE COMPARISON COMPLETED")
