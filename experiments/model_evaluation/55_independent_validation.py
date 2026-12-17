# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 308
# ============================================================
# INDEPENDENT INFERENCE AND PREPROCESSING SENSITIVITY AUDIT
# ============================================================

import gc
import time
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm.auto import tqdm

audit_start = time.perf_counter()

assert torch.cuda.is_available(), "GPU is required."

INFERENCE_AUDIT_DIR = AUDIT_DIR / "inference_validation"
INFERENCE_AUDIT_DIR.mkdir(parents=True, exist_ok=True)

AUDIT_BATCH_SIZE = 32
AUDIT_SEED = 42

# ------------------------------------------------------------
# 1. STRATIFIED TRAIN-ONLY SAMPLE
# ------------------------------------------------------------

sample_parts = []

train_audit_frame = ai_inference_df.loc[
    ai_inference_df["split"].eq("train")
].copy()

for (dataset, condition), group in train_audit_frame.groupby(
    ["dataset", "condition_normalized"]
):

    # Larger sample for contrast conditions.
    sample_size = 32 if dataset == "contrast" else 8

    sample_parts.append(
        group.sample(
            n=min(sample_size, len(group)),
            random_state=AUDIT_SEED
        )
    )

inference_audit_sample_df = (
    pd.concat(sample_parts, ignore_index=True)
    .sort_values(IP_KEYS)
    .reset_index(drop=True)
)

assert inference_audit_sample_df["split"].eq("train").all()

assert not inference_audit_sample_df.duplicated(
    IP_KEYS
).any()

assert len(
    inference_audit_sample_df[
        ["dataset", "condition_normalized"]
    ].drop_duplicates()
) == 41

print("Selected images:", len(inference_audit_sample_df))
print("Selected datasets:", 6)
print("Selected conditions:", 41)
print("Validation/test images used: 0")

# ------------------------------------------------------------
# 2. LOAD EXISTING PREDICTIONS
# ------------------------------------------------------------

stored_predictions = pd.read_parquet(
    AI_PREDICTION_DIR / "all_model_predictions.parquet"
)

assert len(stored_predictions) == 36800

assert not stored_predictions.duplicated(
    IP_KEYS + ["model"]
).any()

# ------------------------------------------------------------
# 3. INDEPENDENT CATEGORY DECISION
# ------------------------------------------------------------

def independent_category_decision(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    assert probabilities.ndim == 2
    assert probabilities.shape[1] == 1000
    assert np.isfinite(probabilities).all()

    scores = np.column_stack([
        probabilities[:, AI_CATEGORY_MAPPING[category]].mean(axis=1)
        for category in AI_CATEGORY_ORDER
    ])

    # Match original benchmark ranking convention.
    ranking = np.flip(
        np.argsort(scores, axis=1),
        axis=1
    )

    predictions = np.asarray(
        AI_CATEGORY_ORDER
    )[ranking[:, 0]]

    return predictions, scores


# ------------------------------------------------------------
# 4. COMMON SPATIAL PREPROCESSING
# ------------------------------------------------------------

def build_common_transform(weights):

    official = weights.transforms()

    return transforms.Compose([

        transforms.Resize(
            (224, 224),
            interpolation=InterpolationMode.BILINEAR,
            antialias=True
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=official.mean,
            std=official.std
        )
    ])


# ------------------------------------------------------------
# 5. INDEPENDENT IMAGE LOADING
# ------------------------------------------------------------

def independent_prepare_batch(frame, transform):

    tensors = []

    for path in frame["local_image_path"]:

        with Image.open(path) as image:

            image = image.convert("RGB")

            tensors.append(transform(image))

    batch = torch.stack(tensors)

    assert batch.shape[1:] == (3, 224, 224)
    assert torch.isfinite(batch).all()

    return batch.to(
        device=AI_DEVICE,
        dtype=torch.float32
    )


# ------------------------------------------------------------
# 6. INDEPENDENT INFERENCE
# ------------------------------------------------------------

@torch.inference_mode()
def independent_inference(model, batch):

    logits = model(batch)

    assert logits.shape == (len(batch), 1000)
    assert torch.isfinite(logits).all()

    probabilities = (
        torch.softmax(logits.float(), dim=1)
        .cpu()
        .numpy()
    )

    predictions, scores = independent_category_decision(
        probabilities
    )

    return predictions, scores


# ------------------------------------------------------------
# 7. EVALUATE FIVE MODELS
# ------------------------------------------------------------

audit_records = []

for model_name, config in AI_MODEL_CONFIGS.items():

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    weights = config["weights"]

    model = config["builder"](
        weights=weights
    ).to(
        device=AI_DEVICE,
        dtype=torch.float32
    )

    model.eval()
    model.requires_grad_(False)

    official_transform = weights.transforms()
    common_transform = build_common_transform(weights)

    model_reference = stored_predictions.loc[
        stored_predictions["model"].eq(model_name)
    ].copy()

    reference_columns = (
        IP_KEYS
        + ["predicted_category"]
        + [f"score_{c}" for c in AI_CATEGORY_ORDER]
    )

    reference = inference_audit_sample_df.merge(
        model_reference[reference_columns],
        on=IP_KEYS,
        how="left",
        validate="one_to_one"
    )

    assert reference["predicted_category"].notna().all()

    for start in tqdm(
        range(0, len(reference), AUDIT_BATCH_SIZE),
        desc=f"Validating {model_name}"
    ):

        batch_frame = reference.iloc[
            start:start + AUDIT_BATCH_SIZE
        ].copy()

        # Official preprocessing: reproduce baseline.
        official_batch = independent_prepare_batch(
            batch_frame,
            official_transform
        )

        official_predictions, official_scores = (
            independent_inference(model, official_batch)
        )

        # Common preprocessing: resize without center crop.
        common_batch = independent_prepare_batch(
            batch_frame,
            common_transform
        )

        common_predictions, common_scores = (
            independent_inference(model, common_batch)
        )

        stored_scores = batch_frame[
            [f"score_{c}" for c in AI_CATEGORY_ORDER]
        ].to_numpy(dtype=np.float64)

        score_errors = np.max(
            np.abs(official_scores - stored_scores),
            axis=1
        )

        for i, row in enumerate(
            batch_frame.itertuples(index=False)
        ):

            audit_records.append({

                "model": model_name,

                "dataset": row.dataset,

                "source_id": row.source_id,

                "condition_normalized":
                    row.condition_normalized,

                "category": row.category,

                "split": row.split,

                "stored_prediction":
                    row.predicted_category,

                "official_prediction":
                    official_predictions[i],

                "common_prediction":
                    common_predictions[i],

                "stored_correct":
                    int(row.predicted_category == row.category),

                "official_correct":
                    int(official_predictions[i] == row.category),

                "common_correct":
                    int(common_predictions[i] == row.category),

                "prediction_reproduced":
                    bool(
                        official_predictions[i]
                        == row.predicted_category
                    ),

                "preprocessing_prediction_changed":
                    bool(
                        official_predictions[i]
                        != common_predictions[i]
                    ),

                "max_score_error":
                    float(score_errors[i])
            })

        del official_batch, common_batch

    del model

    gc.collect()
    torch.cuda.empty_cache()

inference_validation_df = pd.DataFrame(audit_records)

assert len(inference_validation_df) == (
    len(inference_audit_sample_df)
    * len(AI_MODEL_CONFIGS)
)

assert not inference_validation_df.duplicated(
    IP_KEYS + ["model"]
).any()

# ------------------------------------------------------------
# 8. REPRODUCIBILITY SUMMARY
# ------------------------------------------------------------

reproduction_summary_df = (

    inference_validation_df.groupby("model")

    .agg(

        images=("source_id", "size"),

        reproduced_predictions=(
            "prediction_reproduced", "sum"
        ),

        reproduction_rate=(
            "prediction_reproduced", "mean"
        ),

        mean_score_error=(
            "max_score_error", "mean"
        ),

        max_score_error=(
            "max_score_error", "max"
        )
    )

    .reset_index()
)

reproduction_summary_df["reproduction_pct"] = (
    reproduction_summary_df["reproduction_rate"] * 100
)

print("\nINDEPENDENT PREDICTION REPRODUCTION")

display(reproduction_summary_df.round(8))

# ------------------------------------------------------------
# 9. PREPROCESSING PERFORMANCE SUMMARY
# ------------------------------------------------------------

def summarize_preprocessing(frame, group_columns):

    summary = (

        frame.groupby(group_columns)

        .agg(

            images=("source_id", "size"),

            stored_accuracy=("stored_correct", "mean"),

            official_accuracy=("official_correct", "mean"),

            common_accuracy=("common_correct", "mean"),

            prediction_change_rate=(
                "preprocessing_prediction_changed",
                "mean"
            )
        )

        .reset_index()
    )

    for column in [

        "stored_accuracy",
        "official_accuracy",
        "common_accuracy",
        "prediction_change_rate"
    ]:

        summary[f"{column}_pct"] = summary[column] * 100

    summary["common_difference_pp"] = (

        summary["common_accuracy_pct"]

        - summary["official_accuracy_pct"]
    )

    return summary


preprocessing_global_df = summarize_preprocessing(
    inference_validation_df,
    ["model"]
)

preprocessing_dataset_df = summarize_preprocessing(
    inference_validation_df,
    ["dataset", "model"]
)

preprocessing_condition_df = summarize_preprocessing(
    inference_validation_df,
    ["dataset", "condition_normalized", "model"]
)

print("\nGLOBAL PREPROCESSING COMPARISON")

display(
    preprocessing_global_df[[
        "model",
        "images",
        "official_accuracy_pct",
        "common_accuracy_pct",
        "common_difference_pp",
        "prediction_change_rate_pct"
    ]].round(3)
)

# ------------------------------------------------------------
# 10. LOWEST CONTRAST CONDITION
# ------------------------------------------------------------

lowest_contrast_df = preprocessing_condition_df.loc[

    preprocessing_condition_df["dataset"].eq("contrast")

    & preprocessing_condition_df[
        "condition_normalized"
    ].eq("c01")
]

print("\nLOWEST CONTRAST CONDITION — c01")

display(

    lowest_contrast_df[[
        "model",
        "images",
        "stored_accuracy_pct",
        "official_accuracy_pct",
        "common_accuracy_pct",
        "common_difference_pp"
    ]].round(3)
)

# ------------------------------------------------------------
# 11. DISAGREEMENT INVESTIGATION
# ------------------------------------------------------------

reproduction_disagreements_df = inference_validation_df.loc[
    ~inference_validation_df["prediction_reproduced"]
].copy()

preprocessing_disagreements_df = inference_validation_df.loc[
    inference_validation_df[
        "preprocessing_prediction_changed"
    ]
].copy()

print(
    "\nReproduction disagreements:",
    len(reproduction_disagreements_df)
)

print(
    "Preprocessing prediction changes:",
    len(preprocessing_disagreements_df)
)

if not reproduction_disagreements_df.empty:

    display(
        reproduction_disagreements_df.head(20)
    )

# ------------------------------------------------------------
# 12. PREPROCESSING EFFECT HEATMAP
# ------------------------------------------------------------

preprocessing_effect_matrix = (

    preprocessing_dataset_df.pivot(

        index="dataset",

        columns="model",

        values="common_difference_pp"
    )

    .reindex(

        index=COMPARISON_DATASET_ORDER,

        columns=COMPARISON_ORDER[1:]
    )

    .rename(columns=MODEL_DISPLAY_NAMES)
)

color_limit = max(
    1.0,
    np.abs(
        preprocessing_effect_matrix.to_numpy()
    ).max()
)

fig, ax = plt.subplots(figsize=(12, 6))

sns.heatmap(

    preprocessing_effect_matrix,

    annot=True,

    fmt="+.2f",

    cmap="RdBu",

    center=0,

    vmin=-color_limit,

    vmax=color_limit,

    linewidths=0.5,

    cbar_kws={
        "label": "Common minus official accuracy (pp)"
    },

    ax=ax
)

ax.set_title(
    "Sensitivity to Common Spatial Preprocessing"
)

ax.set_xlabel("Model")
ax.set_ylabel("Distortion Type")

fig.tight_layout()

for extension in ["png", "svg"]:

    fig.savefig(

        INFERENCE_AUDIT_DIR
        / f"preprocessing_sensitivity.{extension}",

        dpi=300,

        bbox_inches="tight"
    )

plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 13. SAVE AUDIT RESULTS
# ------------------------------------------------------------

inference_audit_sample_df.to_parquet(

    INFERENCE_AUDIT_DIR / "audit_sample.parquet",

    index=False
)

inference_validation_df.to_parquet(

    INFERENCE_AUDIT_DIR / "inference_validation.parquet",

    index=False
)

inference_audit_tables = {

    "001_reproduction_summary":
        reproduction_summary_df,

    "002_global_preprocessing":
        preprocessing_global_df,

    "003_dataset_preprocessing":
        preprocessing_dataset_df,

    "004_condition_preprocessing":
        preprocessing_condition_df,

    "005_lowest_contrast":
        lowest_contrast_df,

    "006_reproduction_disagreements":
        reproduction_disagreements_df,

    "007_preprocessing_disagreements":
        preprocessing_disagreements_df
}

for name, table in inference_audit_tables.items():

    table.to_csv(

        INFERENCE_AUDIT_DIR / f"{name}.csv",

        index=False
    )

# ------------------------------------------------------------
# 14. FINAL AUDIT STATUS
# ------------------------------------------------------------

print("\n" + "=" * 65)

print("INDEPENDENT INFERENCE AUDIT SUMMARY")

print("=" * 65)

print("Models evaluated:", len(AI_MODEL_CONFIGS))

print("Unique sample images:", len(inference_audit_sample_df))

print(
    "Official preprocessing predictions:",
    len(inference_validation_df)
)

print(
    "Common preprocessing predictions:",
    len(inference_validation_df)
)

print(
    "Total new predictions:",
    len(inference_validation_df) * 2
)

print(
    "Reproduced predictions:",
    inference_validation_df[
        "prediction_reproduced"
    ].sum()
)

print(
    "Reproduction rate (%):",
    round(
        inference_validation_df[
            "prediction_reproduced"
        ].mean() * 100,
        4
    )
)

print(
    "Maximum category score error:",
    inference_validation_df["max_score_error"].max()
)

print("Validation/test images used: 0")
print("Existing predictions modified: 0")
print("Existing features modified: 0")

print(
    "Elapsed seconds:",
    round(time.perf_counter() - audit_start, 2)
)

if reproduction_disagreements_df.empty:

    print("\nPREDICTION REPRODUCTION: PASSED")

else:

    print("\nPREDICTION REPRODUCTION: REVIEW REQUIRED")

print("PREPROCESSING SENSITIVITY ANALYSIS COMPLETED")
