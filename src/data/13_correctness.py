# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 26
human_df["is_correct"] = (
    human_df["object_response"].notna()
    & human_df["category"].notna()
    & (
        human_df["object_response"]
        == human_df["category"]
    )
).astype(int)

print("İnsan deney kayıtları:")

display(
    human_df[
        [
            "dataset",
            "category",
            "object_response",
            "condition",
            "rt",
            "is_correct"
        ]
    ].head(10)
)

print("\nGenel ham doğruluk oranı:")

print(f"%{human_df['is_correct'].mean() * 100:.2f}")
