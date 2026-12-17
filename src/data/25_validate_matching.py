# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 50
dataset_metadata = {}
dataset_comparisons = {}
validation_results = []
validation_errors = {}

for dataset in SELECTED_DATASETS:

    print(f"\n{'=' * 60}")

    if dataset not in dataset_dirs:

        validation_errors[dataset] = (
            "Veri seti hazırlanamadı."
        )

        continue

    try:
        metadata = prepare_image_metadata(
            dataset,
            dataset_dirs[dataset]
        )

        comparison = validate_dataset(
            human_df,
            metadata,
            dataset
        )

        dataset_metadata[dataset] = metadata
        dataset_comparisons[dataset] = comparison

        validation_results.append(
            comparison.attrs["validation_summary"]
        )

    except Exception as error:

        validation_errors[dataset] = str(error)

        print(f"{dataset}: {error}")


# Genel doğrulama raporu
validation_summary_df = pd.DataFrame(
    validation_results
)

print("\nVISUALLIMIT — Genel Eşleştirme Raporu")
print("=" * 60)

print("İşlenen veri seti:", len(dataset_metadata))
print("Hatalı veri seti:", len(validation_errors))

display(
    validation_summary_df.round(2)
)

if validation_errors:

    display(
        pd.DataFrame(
            validation_errors.items(),
            columns=["dataset", "error"]
        )
    )


# Nihai eşleştirme kontrolü
all_datasets_validated = (
    len(dataset_metadata) == len(SELECTED_DATASETS)
    and not validation_errors
    and not validation_summary_df.empty
    and validation_summary_df["unmatched_human"].eq(0).all()
    and validation_summary_df["unmatched_model"].eq(0).all()
    and validation_summary_df["ambiguous_keys"].eq(0).all()
)

if all_datasets_validated:

    print("\nBAŞARILI: Tüm veri setlerinin metadata eşleşmesi doğrulandı.")

else:

    print("\nUYARI: İncelenmesi gereken eşleştirme sonuçları mevcut.")
