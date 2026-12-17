# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 34
image_summary = (
    human_df.groupby("dataset")
    .agg(
        total_trials=("imagename", "size"),
        unique_images=("imagename", "nunique"),
        categories=("category", "nunique"),
        conditions=("condition", "nunique")
    )
    .reset_index()
)

display(image_summary)

print("\nÖrnek görüntü dosya isimleri:")

for dataset in SELECTED_DATASETS:

    subset = human_df[
        human_df["dataset"] == dataset
    ]

    print(f"\n{dataset}:")

    for name in subset["imagename"].head(3):
        print(name)
