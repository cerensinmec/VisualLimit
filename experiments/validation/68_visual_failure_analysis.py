# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 338
# ============================================================
# QUALITATIVE VISUAL FAILURE ANALYSIS
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

FAILURE_DIR = PROJECT_DIR / "visual_failure_analysis"
FAILURE_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# 1. Restore final test predictions
# ------------------------------------------------------------

failure_predictions = pd.read_parquet(
    FINAL_DIR / "final_predictions.parquet"
)

failure_human = pd.read_parquet(
    FINAL_DIR / "human_test_reference.parquet"
)

failure_keys = IP_KEYS + ["split"]

failure_baseline = (
    failure_predictions.loc[
        failure_predictions["method"].eq("Baseline")
    ][failure_keys + [
        "model",
        "predicted_category",
        "correct"
    ]]
    .rename(columns={
        "predicted_category": "baseline_prediction",
        "correct": "baseline_correct"
    })
)

failure_hybrid = (
    failure_predictions.loc[
        failure_predictions["method"].eq("Hybrid")
    ][failure_keys + [
        "model",
        "predicted_category",
        "correct",
        "selected_filter"
    ]]
    .rename(columns={
        "predicted_category": "hybrid_prediction",
        "correct": "hybrid_correct"
    })
)

failure_df = failure_baseline.merge(
    failure_hybrid,
    on=failure_keys + ["model"],
    validate="one_to_one"
)

failure_df = failure_df.merge(
    failure_human[
        failure_keys + [
            "human_accuracy",
            "human_trials",
            "correct_responses"
        ]
    ],
    on=failure_keys,
    validate="many_to_one"
)

failure_df = failure_df.merge(
    final_test_df[
        failure_keys + ["image_path"]
    ],
    on=failure_keys,
    validate="many_to_one"
)

assert len(failure_df) == 5 * 1096
assert failure_df["split"].eq("test").all()

# ------------------------------------------------------------
# 2. Identify failure types
# ------------------------------------------------------------

failure_df["failure_type"] = np.select(
    [
        failure_df["baseline_correct"]
        & ~failure_df["hybrid_correct"],

        ~failure_df["baseline_correct"]
        & ~failure_df["hybrid_correct"]
    ],
    [
        "New error",
        "Persistent error"
    ],
    default="Not a failure"
)

failure_candidates = failure_df.loc[
    ~failure_df["hybrid_correct"]
].copy()

failure_candidates["filter_applied"] = (
    failure_candidates["selected_filter"]
    .ne("original")
)

failure_candidates["prediction_changed"] = (
    failure_candidates["baseline_prediction"]
    .ne(failure_candidates["hybrid_prediction"])
)

# ------------------------------------------------------------
# 3. Select five diverse failure examples
# ------------------------------------------------------------

failure_selected = []

used_sources = set()
used_datasets = set()

for model_index, model_name in enumerate(FINAL_MODELS):

    candidates = failure_candidates.loc[
        failure_candidates["model"].eq(model_name)
        & ~failure_candidates["source_id"].isin(
            used_sources
        )
    ].copy()

    assert len(candidates) > 0

    # Alternate between newly created errors
    # and persistent classification errors.

    preferred_type = (
        "New error"
        if model_index % 2 == 0
        else "Persistent error"
    )

    candidates["preferred_failure"] = (
        candidates["failure_type"]
        .eq(preferred_type)
    )

    candidates["new_dataset"] = (
        ~candidates["dataset"].isin(used_datasets)
    )

    candidates = candidates.sort_values(
        [
            "preferred_failure",
            "new_dataset",
            "filter_applied",
            "human_accuracy",
            "prediction_changed",
            "source_id"
        ],
        ascending=[
            False,
            False,
            False,
            False,
            False,
            True
        ]
    )

    selected = candidates.iloc[0].copy()

    failure_selected.append(selected)

    used_sources.add(selected["source_id"])
    used_datasets.add(selected["dataset"])

failure_examples_df = pd.DataFrame(
    failure_selected
).reset_index(drop=True)

failure_examples_df.insert(
    0,
    "example_id",
    np.arange(1, 6)
)

assert len(failure_examples_df) == 5
assert failure_examples_df["model"].nunique() == 5
assert failure_examples_df["source_id"].nunique() == 5
assert not failure_examples_df["hybrid_correct"].any()

# ------------------------------------------------------------
# 4. Reconstruct selected spectral transformations
# ------------------------------------------------------------

failure_visuals = []

for _, row in failure_examples_df.iterrows():

    with Image.open(row["image_path"]) as image:

        original = np.asarray(
            image.convert("RGB")
        ).copy()

    filter_name = row["selected_filter"]

    spectrum, bands = aso_fourier(original)

    filtered, clipping_rate = aso_apply_filter(
        spectrum,
        bands,
        ASO_FILTERS[filter_name]
    )

    pixel_difference = np.mean(
        np.abs(
            original.astype(np.float64)
            - filtered.astype(np.float64)
        )
    )

    failure_visuals.append({
        "original": original,
        "filtered": filtered,
        "clipping_rate": clipping_rate,
        "mean_absolute_pixel_difference":
            pixel_difference
    })

failure_examples_df["clipping_rate"] = [
    item["clipping_rate"]
    for item in failure_visuals
]

failure_examples_df["pixel_difference"] = [
    item["mean_absolute_pixel_difference"]
    for item in failure_visuals
]

# ------------------------------------------------------------
# 5. Display failure example table
# ------------------------------------------------------------

display(
    failure_examples_df[[
        "example_id",
        "model",
        "dataset",
        "condition_normalized",
        "category",
        "baseline_prediction",
        "hybrid_prediction",
        "human_accuracy",
        "selected_filter",
        "failure_type",
        "clipping_rate"
    ]].round(4)
)

# ------------------------------------------------------------
# 6. Visual comparison
# ------------------------------------------------------------

fig, axes = plt.subplots(
    5, 3,
    figsize=(13, 19),
    gridspec_kw={
        "width_ratios": [1, 1, 1.35]
    }
)

for index, row in failure_examples_df.iterrows():

    visual = failure_visuals[index]

    original = visual["original"]
    filtered = visual["filtered"]

    axes[index, 0].imshow(original)

    axes[index, 0].set_title(
        f"Example {index + 1} — Original\n"
        f"Baseline: {row['baseline_prediction']}",
        fontsize=10
    )

    axes[index, 1].imshow(filtered)

    axes[index, 1].set_title(
        f"Spectral transformation\n"
        f"Hybrid: {row['hybrid_prediction']}",
        fontsize=10
    )

    details = (
        f"Model: {row['model']}\n\n"
        f"True category: {row['category']}\n"
        f"Dataset: {row['dataset']}\n"
        f"Condition: {row['condition_normalized']}\n\n"
        f"Human accuracy: "
        f"{row['human_accuracy'] * 100:.0f}%\n"
        f"Correct human responses: "
        f"{row['correct_responses']}/"
        f"{row['human_trials']}\n\n"
        f"Filter: {row['selected_filter']}\n"
        f"Failure: {row['failure_type']}\n"
        f"Clipping: "
        f"{row['clipping_rate'] * 100:.2f}%"
    )

    axes[index, 2].text(
        0.02,
        0.5,
        details,
        transform=axes[index, 2].transAxes,
        fontsize=10,
        verticalalignment="center"
    )

    for ax in axes[index]:
        ax.axis("off")

fig.suptitle(
    "Qualitative Failure Analysis of the Hybrid Method",
    fontsize=16,
    y=0.995
)

plt.tight_layout()

fig.savefig(
    FAILURE_DIR / "001_visual_failure_examples.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FAILURE_DIR / "001_visual_failure_examples.svg",
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 7. Save individual example images
# ------------------------------------------------------------

for index, visual in enumerate(failure_visuals):

    Image.fromarray(
        visual["original"]
    ).save(
        FAILURE_DIR
        / f"example_{index + 1}_original.png"
    )

    Image.fromarray(
        visual["filtered"]
    ).save(
        FAILURE_DIR
        / f"example_{index + 1}_filtered.png"
    )

# ------------------------------------------------------------
# 8. Save analysis results
# ------------------------------------------------------------

failure_examples_df.to_csv(
    FAILURE_DIR / "selected_failure_examples.csv",
    index=False
)

failure_type_summary = (
    failure_candidates
    .groupby(["model", "failure_type"])
    .size()
    .reset_index(name="images")
)

failure_type_summary.to_csv(
    FAILURE_DIR / "failure_type_summary.csv",
    index=False
)

display(failure_type_summary)

# ------------------------------------------------------------
# 9. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("VISUAL FAILURE ANALYSIS COMPLETED")
print("=" * 60)

print("Selected examples:", len(failure_examples_df))

print(
    "Represented models:",
    failure_examples_df["model"].nunique()
)

print(
    "Represented distortion types:",
    failure_examples_df["dataset"].nunique()
)

print(
    "New errors:",
    failure_examples_df["failure_type"]
    .eq("New error").sum()
)

print(
    "Persistent errors:",
    failure_examples_df["failure_type"]
    .eq("Persistent error").sum()
)

print("Unique source images: 5")
print("Saved individual images: 10")
print("Saved tables: 2")
print("Saved comparison figures: 1")
print("New GPU predictions: 0")
print("New model training: 0")
print("Previous results modified: 0")

print("\nResults saved to:", FAILURE_DIR)
