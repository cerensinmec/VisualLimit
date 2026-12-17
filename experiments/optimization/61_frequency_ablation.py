# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 321
# ============================================================
# FREQUENCY BAND ABLATION ANALYSIS
# ============================================================

import time
import gc
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from sklearn.metrics import f1_score

ablation_start = time.perf_counter()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

ABLATION_DIR = PROJECT_DIR / "frequency_ablation"
ABLATION_DIR.mkdir(parents=True, exist_ok=True)

ABLATION_BANDS = {
    "very_low": (0.0, 0.05),
    "low": (0.05, 0.15),
    "middle": (0.15, 0.30),
    "high": (0.30, np.inf)
}

ABLATION_MODELS = list(AI_MODEL_CONFIGS)
ABLATION_BATCH_SIZE = 32
ABLATION_SEED = 42

assert len(ABLATION_MODELS) == 5

# ------------------------------------------------------------
# 2. Stratified training sample
# ------------------------------------------------------------

ablation_train_df = ai_inference_df.loc[
    ai_inference_df["split"].eq("train")
].copy()

sample_parts = []

for (dataset, condition), group in (
    ablation_train_df.groupby(
        ["dataset", "condition_normalized"]
    )
):

    sample_size = (
        32 if dataset == "contrast" else 8
    )

    sample_parts.append(
        group.sample(
            n=min(sample_size, len(group)),
            random_state=ABLATION_SEED
        )
    )

ablation_sample_df = (
    pd.concat(sample_parts, ignore_index=True)
    .sort_values(IP_KEYS)
    .reset_index(drop=True)
)

assert ablation_sample_df["split"].eq("train").all()

assert not ablation_sample_df.duplicated(
    IP_KEYS
).any()

print("Sample images:", len(ablation_sample_df))
print("Models:", len(ABLATION_MODELS))
print("Frequency bands:", len(ABLATION_BANDS))

print(
    "Expected new predictions:",
    len(ablation_sample_df)
    * len(ABLATION_MODELS)
    * len(ABLATION_BANDS)
)

# ------------------------------------------------------------
# 3. Fourier band removal
# ------------------------------------------------------------

def remove_frequency_band(rgb, band_name):

    rgb = np.asarray(
        rgb,
        dtype=np.float64
    )

    height, width = rgb.shape[:2]

    fy = np.fft.fftfreq(height)
    fx = np.fft.fftfreq(width)

    radius = np.sqrt(
        fy[:, None] ** 2
        + fx[None, :] ** 2
    )

    lower, upper = ABLATION_BANDS[band_name]

    removal_mask = (
        (radius >= lower)
        & (radius < upper)
    )

    # Preserve the DC component.
    removal_mask[0, 0] = False

    spectrum = np.fft.fft2(
        rgb,
        axes=(0, 1)
    )

    original_energy = np.sum(
        np.abs(spectrum[removal_mask]) ** 2
    )

    filtered_spectrum = spectrum.copy()

    filtered_spectrum[removal_mask] = 0

    reconstructed = np.fft.ifft2(
        filtered_spectrum,
        axes=(0, 1)
    )

    imaginary_error = np.max(
        np.abs(reconstructed.imag)
    )

    assert imaginary_error < 1e-8

    reconstructed = reconstructed.real

    # Verify removal before clipping and quantization.
    verification_spectrum = np.fft.fft2(
        reconstructed,
        axes=(0, 1)
    )

    residual_energy = np.sum(
        np.abs(
            verification_spectrum[removal_mask]
        ) ** 2
    )

    if original_energy > 1e-8:

        assert (
            residual_energy / original_energy
            < 1e-10
        )

    clipping_rate = np.mean(
        (reconstructed < -1e-8)
        | (reconstructed > 255 + 1e-8)
    )

    output = np.rint(
        np.clip(reconstructed, 0, 255)
    ).astype(np.uint8)

    return output, float(clipping_rate)


# ------------------------------------------------------------
# 4. Synthetic validation
# ------------------------------------------------------------

constant_image = np.full(
    (128, 128, 3),
    127,
    dtype=np.uint8
)

for band in ABLATION_BANDS:

    filtered, _ = remove_frequency_band(
        constant_image,
        band
    )

    np.testing.assert_array_equal(
        filtered,
        constant_image
    )

# Synthetic sinusoidal signal at 0.125 cycles/pixel.

x = np.arange(128)

signal = (
    127 + 60 * np.sin(
        2 * np.pi * 0.125 * x
    )
)

synthetic_image = np.tile(
    signal[None, :, None],
    (128, 1, 3)
)

filtered_signal, _ = remove_frequency_band(
    synthetic_image,
    "low"
)

assert np.std(filtered_signal) < 1.0

print("Fourier validation: PASSED")

# ------------------------------------------------------------
# 5. Prepare ablated images once
# ------------------------------------------------------------

ablation_images = {
    band: []
    for band in ABLATION_BANDS
}

ablation_clipping_records = []

for row_index, row in (
    ablation_sample_df.iterrows()
):

    image_path = row["local_image_path"]

    with Image.open(image_path) as image:

        rgb = np.asarray(
            image.convert("RGB")
        )

    for band in ABLATION_BANDS:

        filtered, clipping_rate = (
            remove_frequency_band(
                rgb,
                band
            )
        )

        ablation_images[band].append(
            Image.fromarray(filtered)
        )

        ablation_clipping_records.append({
            "row_index": row_index,
            "dataset": row["dataset"],
            "band": band,
            "clipping_rate": clipping_rate
        })

ablation_clipping_df = pd.DataFrame(
    ablation_clipping_records
)

print("Ablated images prepared.")

# ------------------------------------------------------------
# 6. Five-model inference
# ------------------------------------------------------------

ablation_prediction_parts = []

for model_name in ABLATION_MODELS:

    print("\nMODEL:", model_name)

    config = AI_MODEL_CONFIGS[model_name]

    model = config["builder"](
        weights=config["weights"]
    ).to(AI_DEVICE).float().eval()

    model.requires_grad_(False)

    transform = config["weights"].transforms()

    baseline_df = pd.read_parquet(
        AI_PREDICTION_DIR
        / model_name
        / "predictions.parquet"
    )

    baseline_df = (
        ablation_sample_df[IP_KEYS]
        .merge(
            baseline_df[
                IP_KEYS
                + ["predicted_category", "correct"]
            ],
            on=IP_KEYS,
            how="left",
            validate="one_to_one"
        )
    )

    assert baseline_df[
        "predicted_category"
    ].notna().all()

    # Reuse original predictions.

    baseline_part = ablation_sample_df[
        IP_KEYS + ["split"]
    ].copy()

    baseline_part["model"] = model_name
    baseline_part["intervention"] = "baseline"

    baseline_part["predicted_category"] = (
        baseline_df["predicted_category"]
        .to_numpy()
    )

    baseline_part["correct"] = (
        baseline_part["predicted_category"]
        == baseline_part["category"]
    )

    ablation_prediction_parts.append(
        baseline_part
    )

    # Evaluate each removed frequency band.

    for band, images in ablation_images.items():

        predictions = []

        for start in range(
            0,
            len(images),
            ABLATION_BATCH_SIZE
        ):

            batch_images = images[
                start:start + ABLATION_BATCH_SIZE
            ]

            batch = torch.stack([
                transform(image)
                for image in batch_images
            ]).to(AI_DEVICE)

            with torch.inference_mode():

                logits = model(batch)

                probabilities = torch.softmax(
                    logits,
                    dim=1
                ).cpu().numpy()

            category_scores = (
                probabilities.astype(np.float64)
                @ AI_MAPPING_MATRIX
            )

            predicted_indices = np.flip(
                np.argsort(
                    category_scores,
                    axis=1
                ),
                axis=1
            )[:, 0]

            predictions.extend(
                np.asarray(AI_CATEGORY_ORDER)[
                    predicted_indices
                ].tolist()
            )

        part = ablation_sample_df[
            IP_KEYS + ["split"]
        ].copy()

        part["model"] = model_name

        part["intervention"] = (
            f"remove_{band}"
        )

        part["predicted_category"] = predictions

        part["correct"] = (
            part["predicted_category"]
            == part["category"]
        )

        ablation_prediction_parts.append(part)

        print(
            band,
            "| Accuracy:",
            round(
                part["correct"].mean() * 100,
                2
            ),
            "%"
        )

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# ------------------------------------------------------------
# 7. Performance summary
# ------------------------------------------------------------

ablation_predictions_df = pd.concat(
    ablation_prediction_parts,
    ignore_index=True
)

ablation_predictions_df["false_clock"] = (
    ablation_predictions_df["category"].ne("clock")
    & ablation_predictions_df[
        "predicted_category"
    ].eq("clock")
)

ablation_predictions_df["false_knife"] = (
    ablation_predictions_df["category"].ne("knife")
    & ablation_predictions_df[
        "predicted_category"
    ].eq("knife")
)

ablation_records = []

for (model_name, intervention), group in (
    ablation_predictions_df.groupby(
        ["model", "intervention"]
    )
):

    ablation_records.append({

        "model": model_name,
        "intervention": intervention,

        "images": len(group),

        "accuracy": group["correct"].mean(),

        "macro_f1": f1_score(
            group["category"],
            group["predicted_category"],
            labels=AI_CATEGORY_ORDER,
            average="macro",
            zero_division=0
        ),

        "false_clock": group["false_clock"].sum(),

        "false_knife": group["false_knife"].sum()
    })

ablation_summary_df = pd.DataFrame(
    ablation_records
)

baseline_summary = (
    ablation_summary_df.loc[
        ablation_summary_df[
            "intervention"
        ].eq("baseline")
    ]
    .set_index("model")
)

ablation_summary_df["accuracy_change_pp"] = (
    ablation_summary_df["accuracy"]
    - ablation_summary_df["model"].map(
        baseline_summary["accuracy"]
    )
) * 100

ablation_summary_df["macro_f1_change_pp"] = (
    ablation_summary_df["macro_f1"]
    - ablation_summary_df["model"].map(
        baseline_summary["macro_f1"]
    )
) * 100

ablation_summary_df["false_clock_reduction"] = (
    ablation_summary_df["model"].map(
        baseline_summary["false_clock"]
    )
    - ablation_summary_df["false_clock"]
)

ablation_summary_df["false_knife_reduction"] = (
    ablation_summary_df["model"].map(
        baseline_summary["false_knife"]
    )
    - ablation_summary_df["false_knife"]
)

# Dataset-level performance

ablation_dataset_df = (
    ablation_predictions_df.groupby([
        "model",
        "dataset",
        "intervention"
    ])
    .agg(
        images=("correct", "size"),
        accuracy=("correct", "mean"),
        false_clock=("false_clock", "sum"),
        false_knife=("false_knife", "sum")
    )
    .reset_index()
)

dataset_baseline = (
    ablation_dataset_df.loc[
        ablation_dataset_df[
            "intervention"
        ].eq("baseline"),
        ["model", "dataset", "accuracy"]
    ]
    .rename(
        columns={
            "accuracy": "baseline_accuracy"
        }
    )
)

ablation_dataset_df = ablation_dataset_df.merge(
    dataset_baseline,
    on=["model", "dataset"],
    validate="many_to_one"
)

ablation_dataset_df["accuracy_change_pp"] = (
    ablation_dataset_df["accuracy"]
    - ablation_dataset_df["baseline_accuracy"]
) * 100

# ------------------------------------------------------------
# 8. Results
# ------------------------------------------------------------

print("\nFREQUENCY ABLATION RESULTS")

display(
    ablation_summary_df.round(4)
)

print("\nCLIPPING DIAGNOSTICS")

display(
    ablation_clipping_df.groupby("band")
    ["clipping_rate"]
    .agg(["mean", "max"])
    .mul(100)
    .round(3)
)

# ------------------------------------------------------------
# 9. Visualizations
# ------------------------------------------------------------

band_order = [
    f"remove_{band}"
    for band in ABLATION_BANDS
]

plot_df = ablation_summary_df.loc[
    ablation_summary_df[
        "intervention"
    ].ne("baseline")
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 6)
)

for ax, metric, title in [

    (
        axes[0],
        "accuracy_change_pp",
        "Accuracy Change After Band Removal"
    ),

    (
        axes[1],
        "false_clock_reduction",
        "Reduction in False Clock Predictions"
    )
]:

    matrix = plot_df.pivot(
        index="model",
        columns="intervention",
        values=metric
    ).reindex(
        index=ABLATION_MODELS,
        columns=band_order
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".1f",
        cmap="RdBu",
        center=0,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(title)

fig.tight_layout()

fig.savefig(
    ABLATION_DIR / "frequency_ablation_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# Dataset-specific frequency sensitivity

dataset_plot = ablation_dataset_df.loc[
    ablation_dataset_df[
        "intervention"
    ].ne("baseline")
]

matrix = dataset_plot.pivot(
    index=["dataset", "model"],
    columns="intervention",
    values="accuracy_change_pp"
).reindex(columns=band_order)

fig, ax = plt.subplots(figsize=(10, 14))

sns.heatmap(
    matrix,
    annot=True,
    fmt=".1f",
    cmap="RdBu",
    center=0,
    linewidths=0.4,
    ax=ax
)

ax.set_title(
    "Dataset-Specific Frequency Sensitivity (pp)"
)

fig.tight_layout()

fig.savefig(
    ABLATION_DIR / "dataset_frequency_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 10. Save and validate
# ------------------------------------------------------------

expected_rows = (
    len(ablation_sample_df)
    * len(ABLATION_MODELS)
    * (len(ABLATION_BANDS) + 1)
)

assert len(ablation_predictions_df) == expected_rows

assert ablation_predictions_df[
    "split"
].eq("train").all()

assert not ablation_predictions_df.duplicated(
    IP_KEYS + ["model", "intervention"]
).any()

assert len(ablation_summary_df) == 25

ablation_predictions_df.to_parquet(
    ABLATION_DIR / "ablation_predictions.parquet",
    index=False
)

ablation_summary_df.to_csv(
    ABLATION_DIR / "ablation_summary.csv",
    index=False
)

ablation_dataset_df.to_csv(
    ABLATION_DIR / "ablation_dataset_summary.csv",
    index=False
)

ablation_clipping_df.to_csv(
    ABLATION_DIR / "clipping_diagnostics.csv",
    index=False
)

del ablation_images
gc.collect()

print("\n" + "=" * 60)
print("FREQUENCY ABLATION COMPLETED")
print("=" * 60)

print("Models:", len(ABLATION_MODELS))
print("Images:", len(ablation_sample_df))
print("Total prediction records:", expected_rows)

print(
    "New GPU predictions:",
    len(ablation_sample_df)
    * len(ABLATION_MODELS)
    * len(ABLATION_BANDS)
)

print("Test images used: 0")
print("Original predictions modified: 0")
print("Original features modified: 0")

print(
    "Elapsed seconds:",
    round(
        time.perf_counter() - ablation_start,
        2
    )
)
