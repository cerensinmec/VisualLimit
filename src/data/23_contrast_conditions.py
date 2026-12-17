# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 46
import matplotlib.pyplot as plt

conditions = sorted(
    contrast_model_df["condition"].unique(),
    key=lambda value: int(value.removeprefix("c")),
    reverse=True
)

fig, axes = plt.subplots(
    2, 4,
    figsize=(16, 8)
)

for ax in axes.flat:
    ax.axis("off")

for ax, condition in zip(axes.flat, conditions):

    sample = contrast_model_df[
        contrast_model_df["condition"] == condition
    ].sample(
        n=1,
        random_state=42
    ).iloc[0]

    with Image.open(sample["image_path"]) as image:
        ax.imshow(image.convert("RGB"))

    ax.set_title(
        f"Kategori: {sample['category']}\n"
        f"Kontrast: %{int(condition.removeprefix('c'))}",
        fontsize=11
    )

fig.suptitle(
    "VisualLimit — Contrast Deney Görüntüleri",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout()
plt.show()
