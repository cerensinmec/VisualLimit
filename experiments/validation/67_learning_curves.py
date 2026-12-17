# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 335
# ============================================================
# ADAPTIVE SELECTOR LEARNING CURVES
# ============================================================

import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score

lc_start = time.perf_counter()

LC_DIR = PROJECT_DIR / "learning_curves"
LC_DIR.mkdir(exist_ok=True)

LC_FIGURE_DIR = LC_DIR / "figures"
LC_FIGURE_DIR.mkdir(exist_ok=True)

LC_FRACTIONS = [0.2, 0.4, 0.6, 0.8, 1.0]
LC_SEEDS = [42, 123, 2026]

# ------------------------------------------------------------
# 1. Restore saved features and row order
# ------------------------------------------------------------

lc_rows = pd.read_csv(
    ASO_DIR / "image_row_order.csv",
    dtype=str,
    keep_default_na=False
)

lc_X = np.load(
    ASO_DIR / "spectral_features.npy"
)

lc_labels = lc_rows["category"].to_numpy()

lc_train_mask = lc_rows["split"].eq(
    "train"
).to_numpy()

lc_val_mask = lc_rows["split"].isin(
    ["val", "validation"]
).to_numpy()

assert lc_X.shape == (1624, 9)
assert np.isfinite(lc_X).all()

assert lc_train_mask.sum() == 520
assert lc_val_mask.sum() == 1104

assert not lc_rows["split"].eq("test").any()

assert set(
    lc_rows.loc[lc_train_mask, "source_id"]
).isdisjoint(
    set(lc_rows.loc[lc_val_mask, "source_id"])
)

print("Saved features: PASSED")
print("Train images:", lc_train_mask.sum())
print("Validation images:", lc_val_mask.sum())
print("Test images used: 0")

# ------------------------------------------------------------
# 2. Nested source-grouped training subsets
# ------------------------------------------------------------

lc_train_sources = np.sort(
    lc_rows.loc[
        lc_train_mask, "source_id"
    ].unique()
)

lc_subsets = {}

for seed in LC_SEEDS:

    rng = np.random.default_rng(seed)

    ordered_sources = rng.permutation(
        lc_train_sources
    )

    for fraction in LC_FRACTIONS:

        n_sources = max(
            1,
            int(np.ceil(
                len(ordered_sources) * fraction
            ))
        )

        selected_sources = ordered_sources[
            :n_sources
        ]

        mask = (
            lc_train_mask
            & lc_rows["source_id"].isin(
                selected_sources
            ).to_numpy()
        )

        lc_subsets[(seed, fraction)] = mask

# ------------------------------------------------------------
# 3. Load previous validation results
# ------------------------------------------------------------

lc_previous = pd.read_csv(
    ASO_DIR / "seed_results.csv"
)

lc_records = []
lc_reproduction_records = []

lc_fit_count = 0

# ------------------------------------------------------------
# 4. Evaluate all five models
# ------------------------------------------------------------

for model_name in FINAL_MODELS:

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    config = final_spectral_configs[
        model_name
    ]

    identity = config["identity"]

    model_dir = AI_PREDICTION_DIR / model_name

    model_rows = pd.read_csv(
        model_dir / "output_row_order.csv",
        dtype=str,
        keep_default_na=False
    )

    model_rows["probability_index"] = (
        np.arange(len(model_rows))
    )

    aligned = lc_rows.merge(
        model_rows[
            IP_KEYS + [
                "split",
                "probability_index"
            ]
        ],
        on=IP_KEYS + ["split"],
        how="left",
        validate="one_to_one"
    )

    assert len(aligned) == len(lc_rows)

    assert aligned[
        "probability_index"
    ].notna().all()

    indices = aligned[
        "probability_index"
    ].to_numpy(dtype=int)

    with np.load(
        model_dir / "model_outputs.npz"
    ) as saved:

        original_probs = saved[
            "probabilities"
        ][indices]

    filter_predictions = []

    # Restore probabilities for all seven filters.

    for filter_name in ASO_FILTER_NAMES:

        if filter_name == "original":

            probabilities = original_probs

        else:

            checkpoint = (
                ASO_CACHE_DIR
                / (
                    f"{model_name}_{filter_name}_"
                    f"{identity[:16]}.npz"
                )
            )

            assert checkpoint.exists(), (
                f"Missing checkpoint: {checkpoint}"
            )

            with np.load(checkpoint) as saved:

                assert (
                    saved["identity"].item()
                    == identity
                )

                probabilities = saved[
                    "probabilities"
                ]

        assert probabilities.shape == (
            len(lc_rows), 1000
        )

        assert np.isfinite(
            probabilities
        ).all()

        predictions = seed_mean_predict(
            probabilities
        )

        filter_predictions.append(predictions)

    prediction_matrix = np.column_stack(
        filter_predictions
    )

    correctness_matrix = (
        prediction_matrix
        == lc_labels[:, None]
    ).astype(np.float64)

    # --------------------------------------------------------
    # 5. Fit selectors with increasing training data
    # --------------------------------------------------------

    for seed in LC_SEEDS:

        for fraction in LC_FRACTIONS:

            subset_mask = lc_subsets[
                (seed, fraction)
            ]

            selector = RandomForestRegressor(
                n_estimators=200,
                max_depth=6,
                min_samples_leaf=12,
                random_state=seed,
                n_jobs=2
            )

            selector.fit(
                lc_X[subset_mask],
                correctness_matrix[subset_mask]
            )

            lc_fit_count += 1

            train_indices = np.argmax(
                selector.predict(
                    lc_X[subset_mask]
                ),
                axis=1
            )

            val_indices = np.argmax(
                selector.predict(
                    lc_X[lc_val_mask]
                ),
                axis=1
            )

            train_predictions = (
                prediction_matrix[subset_mask][
                    np.arange(subset_mask.sum()),
                    train_indices
                ]
            )

            val_predictions = (
                prediction_matrix[lc_val_mask][
                    np.arange(lc_val_mask.sum()),
                    val_indices
                ]
            )

            train_accuracy = accuracy_score(
                lc_labels[subset_mask],
                train_predictions
            )

            val_accuracy = accuracy_score(
                lc_labels[lc_val_mask],
                val_predictions
            )

            train_f1 = f1_score(
                lc_labels[subset_mask],
                train_predictions,
                labels=FINAL_CATEGORIES,
                average="macro",
                zero_division=0
            )

            val_f1 = f1_score(
                lc_labels[lc_val_mask],
                val_predictions,
                labels=FINAL_CATEGORIES,
                average="macro",
                zero_division=0
            )

            # Verify full-data results against
            # the original ASO experiment.

            if fraction == 1.0:

                reference = lc_previous.loc[
                    lc_previous["model"].eq(
                        model_name
                    )
                    & lc_previous["seed"].eq(seed)
                ]

                assert len(reference) == 1

                np.testing.assert_allclose(
                    val_accuracy,
                    reference["accuracy"].iloc[0],
                    atol=1e-10,
                    rtol=0
                )

                np.testing.assert_allclose(
                    val_f1,
                    reference["macro_f1"].iloc[0],
                    atol=1e-10,
                    rtol=0
                )

                lc_reproduction_records.append({
                    "model": model_name,
                    "seed": seed,
                    "status": "PASSED"
                })

            lc_records.append({
                "model": model_name,
                "seed": seed,
                "train_fraction": fraction,
                "train_images": int(
                    subset_mask.sum()
                ),
                "train_sources": int(
                    lc_rows.loc[
                        subset_mask,
                        "source_id"
                    ].nunique()
                ),
                "train_accuracy": train_accuracy,
                "validation_accuracy": val_accuracy,
                "train_macro_f1": train_f1,
                "validation_macro_f1": val_f1,
                "generalization_gap": (
                    train_accuracy - val_accuracy
                )
            })

            print(
                f"Seed {seed}"
                f" | Data {fraction * 100:.0f}%"
                f" | Train: {train_accuracy * 100:.2f}%"
                f" | Val: {val_accuracy * 100:.2f}%"
            )

# ------------------------------------------------------------
# 6. Aggregate results
# ------------------------------------------------------------

lc_results_df = pd.DataFrame(lc_records)

lc_reproduction_df = pd.DataFrame(
    lc_reproduction_records
)

assert len(lc_results_df) == 75
assert len(lc_reproduction_df) == 15

lc_summary_df = (
    lc_results_df
    .groupby(
        ["model", "train_fraction"],
        sort=False
    )
    .agg(
        runs=("seed", "count"),
        train_images_mean=("train_images", "mean"),

        train_accuracy_mean=(
            "train_accuracy", "mean"
        ),
        train_accuracy_std=(
            "train_accuracy", "std"
        ),

        validation_accuracy_mean=(
            "validation_accuracy", "mean"
        ),
        validation_accuracy_std=(
            "validation_accuracy", "std"
        ),

        train_f1_mean=("train_macro_f1", "mean"),
        train_f1_std=("train_macro_f1", "std"),

        validation_f1_mean=(
            "validation_macro_f1", "mean"
        ),
        validation_f1_std=(
            "validation_macro_f1", "std"
        ),

        gap_mean=("generalization_gap", "mean")
    )
    .reset_index()
)

assert len(lc_summary_df) == 25
assert lc_summary_df["runs"].eq(3).all()

display(lc_summary_df.round(4))

# ------------------------------------------------------------
# 7. Accuracy learning curves
# ------------------------------------------------------------

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 10)
)

axes = axes.ravel()

for ax, model_name in zip(
    axes, FINAL_MODELS
):

    frame = lc_summary_df.loc[
        lc_summary_df["model"].eq(model_name)
    ].sort_values("train_fraction")

    x = frame["train_fraction"].to_numpy() * 100

    for prefix, label in [
        ("train", "Training"),
        ("validation", "Validation")
    ]:

        mean = (
            frame[
                f"{prefix}_accuracy_mean"
            ].to_numpy() * 100
        )

        std = (
            frame[
                f"{prefix}_accuracy_std"
            ].to_numpy() * 100
        )

        ax.plot(
            x, mean,
            marker="o",
            label=label
        )

        ax.fill_between(
            x,
            mean - std,
            mean + std,
            alpha=0.15
        )

    ax.set_title(model_name)
    ax.set_xlabel("Training source groups (%)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.grid(alpha=0.2)
    ax.legend()

axes[-1].axis("off")

fig.suptitle(
    "Adaptive Selector Learning Curves",
    fontsize=16
)

plt.tight_layout()

fig.savefig(
    LC_FIGURE_DIR / "001_accuracy_learning_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 8. Validation Macro F1 learning curves
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(11, 6)
)

for model_name in FINAL_MODELS:

    frame = lc_summary_df.loc[
        lc_summary_df["model"].eq(model_name)
    ].sort_values("train_fraction")

    x = frame["train_fraction"].to_numpy() * 100

    mean = frame[
        "validation_f1_mean"
    ].to_numpy()

    std = frame[
        "validation_f1_std"
    ].to_numpy()

    ax.plot(
        x, mean,
        marker="o",
        label=model_name
    )

    ax.fill_between(
        x,
        mean - std,
        mean + std,
        alpha=0.12
    )

ax.set_xlabel("Training source groups (%)")
ax.set_ylabel("Validation Macro F1")
ax.set_title("Validation Macro F1 Learning Curves")
ax.set_xticks([20, 40, 60, 80, 100])
ax.grid(alpha=0.2)
ax.legend()

plt.tight_layout()

fig.savefig(
    LC_FIGURE_DIR / "002_macro_f1_learning_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 9. Save results
# ------------------------------------------------------------

lc_results_df.to_csv(
    LC_DIR / "individual_learning_curve_results.csv",
    index=False
)

lc_summary_df.to_csv(
    LC_DIR / "learning_curve_summary.csv",
    index=False
)

lc_reproduction_df.to_csv(
    LC_DIR / "reproduction_checks.csv",
    index=False
)

# ------------------------------------------------------------
# 10. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("LEARNING CURVE ANALYSIS COMPLETED")
print("=" * 60)

print("Models:", len(FINAL_MODELS))
print("Training fractions:", len(LC_FRACTIONS))
print("Seeds:", LC_SEEDS)
print("Selector fits:", lc_fit_count)
print("Evaluation records:", len(lc_results_df))
print("Mean ± std combinations:", len(lc_summary_df))
print("Reproduction checks: 15/15")
print("Deep model retraining: 0")
print("New GPU predictions: 0")
print("Test images used: 0")
print("Previous results modified: 0")
print("Saved tables: 3")
print("Saved figures: 2")

print(
    "Elapsed seconds:",
    round(time.perf_counter() - lc_start, 2)
)
