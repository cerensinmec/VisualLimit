# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 48
dataset_archives = {
    "contrast": contrast_archive
}

dataset_dirs = {
    "contrast": contrast_dir
}

download_errors = {}

for dataset in SELECTED_DATASETS:

    if dataset == "contrast":
        continue

    print(f"\n{'=' * 60}")
    print(f"Veri seti: {dataset.upper()}")
    print("=" * 60)

    try:
        archive = download_dataset(dataset)
        directory = extract_dataset(archive, dataset)

        dataset_archives[dataset] = archive
        dataset_dirs[dataset] = directory

    except Exception as error:
        download_errors[dataset] = str(error)
        print(f"Hata: {error}")

print("\nİndirme ve çıkarma özeti")
print("Hazırlanan veri seti:", len(dataset_dirs))
print("Hatalı veri seti:", len(download_errors))

if download_errors:
    display(
        pd.DataFrame(
            download_errors.items(),
            columns=["dataset", "error"]
        )
    )
