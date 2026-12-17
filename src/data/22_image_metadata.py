# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 44
import re
from decimal import Decimal, InvalidOperation
from PIL import Image


# Deney koşullarının standardizasyonu
def normalize_condition(value):

    if pd.isna(value):
        return None

    value = str(value).strip().lower()

    try:
        number = Decimal(value)

        if number.is_infinite():
            return "-inf" if number.is_signed() else "inf"

        if number.is_finite():
            return format(number.normalize(), "f")

    except InvalidOperation:
        pass

    return value


# Görüntü metadata bilgilerinin hazırlanması
def prepare_image_metadata(dataset, image_dir):

    records = []

    for path in sorted(image_dir.rglob("*.png")):

        parts = path.stem.split("_")
        source_id = re.search(r"n\d{8}_\d+$", path.stem)

        if len(parts) < 8 or source_id is None:
            raise ValueError(
                f"Geçersiz görüntü adı: {path.name}"
            )

        records.append({
            "dataset": dataset,
            "imagename": path.name,
            "condition": parts[3],
            "condition_normalized": normalize_condition(parts[3]),
            "category": parts[4],
            "source_id": source_id.group(),
            "image_path": str(path)
        })

    if not records:
        raise ValueError(f"{dataset}: Görüntü bulunamadı.")

    return pd.DataFrame(records)


# İnsan ve model verilerinin doğrulanması
def validate_dataset(human_data, model_data, dataset):

    human = human_data.loc[
        human_data["dataset"] == dataset
    ].copy()

    model = model_data.copy()

    if human.empty or model.empty:
        raise ValueError(f"{dataset}: Eksik veri seti.")

    human["source_id"] = human["imagename"].str.extract(
        r"(n\d{8}_\d+)\.[^.]+$",
        expand=False
    )

    # Orijinal koşul bilgileri korunur
    for frame in [human, model]:

        frame["condition_normalized"] = (
            frame["condition"].map(normalize_condition)
        )

        condition_check = (
            frame.groupby("condition_normalized")["condition"]
            .nunique()
        )

        if (condition_check > 1).any():
            raise ValueError(
                f"{dataset}: Birden fazla özgün koşul "
                "aynı standart değere dönüştü."
            )

    group_keys = [
        "condition_normalized",
        "category"
    ]

    match_keys = [
        "source_id",
        "condition_normalized",
        "category"
    ]

    if (
        human[match_keys].isna().any().any()
        or model[match_keys].isna().any().any()
    ):
        raise ValueError("Eksik eşleştirme bilgisi bulundu.")

    # Koşul ve kategori uyumluluğu
    comparison = pd.concat(
        [
            human.groupby(group_keys)
            .size()
            .rename("human_trials"),

            model.groupby(group_keys)
            .size()
            .rename("model_images")
        ],
        axis=1
    ).fillna(0).astype(int).reset_index()

    common_groups = (
        (comparison["human_trials"] > 0)
        & (comparison["model_images"] > 0)
    ).sum()

    # Birleşik eşleştirme kontrolü
    matching = pd.concat(
        [
            human.groupby(match_keys)
            .size()
            .rename("human_trials"),

            model.groupby(match_keys)
            .size()
            .rename("model_images")
        ],
        axis=1
    ).fillna(0).astype(int).reset_index()

    matched = matching[
        (matching["human_trials"] > 0)
        & (matching["model_images"] > 0)
    ]

    matched_human = matched["human_trials"].sum()
    matched_model = matched["model_images"].sum()

    ambiguous_keys = (
        matching["model_images"] > 1
    ).sum()

    common_sources = (
        set(human["source_id"])
        & set(model["source_id"])
    )

    human_match_rate = 100 * matched_human / len(human)
    model_match_rate = 100 * matched_model / len(model)

    group_match_rate = (
        100 * common_groups / len(comparison)
    )

    # Doğrulama sonuçları
    print(f"\n{dataset.upper()} — Veri Doğrulama")
    print("=" * 60)

    print("İnsan deney kaydı:", len(human))
    print("Model görüntüsü:", len(model))
    print("Ortak kaynak görüntü:", len(common_sources))

    print(
        "Ortak kategori:",
        len(set(human["category"]) & set(model["category"]))
    )

    print(
        "Ortak koşul:",
        len(
            set(human["condition_normalized"])
            & set(model["condition_normalized"])
        )
    )

    print(
        "Grup uyumluluğu:",
        f"{common_groups}/{len(comparison)}",
        f"(%{group_match_rate:.2f})"
    )

    print("\nBirleşik Eşleştirme Sonuçları")
    print("-" * 60)

    print("Eşleşen insan kaydı:", matched_human)
    print("Eşleşmeyen insan kaydı:", len(human) - matched_human)

    print("Eşleşen model görüntüsü:", matched_model)
    print("Eşleşmeyen model görüntüsü:", len(model) - matched_model)

    print(f"İnsan eşleşme oranı: %{human_match_rate:.2f}")
    print(f"Model eşleşme oranı: %{model_match_rate:.2f}")

    print("Belirsiz eşleştirme anahtarı:", ambiguous_keys)

    print("\nStandartlaştırılmış koşul dağılımı:")

    display(
        comparison.groupby("condition_normalized")[
            ["human_trials", "model_images"]
        ].sum()
    )

    print("\nGörüntü anahtarı başına insan yanıtı:")

    display(
        matched["human_trials"]
        .value_counts()
        .sort_index()
        .rename_axis("human_responses_per_key")
        .rename("key_count")
        .to_frame()
    )

    # Sonuçların sonraki analizler için saklanması
    comparison.attrs["validation_summary"] = {
        "dataset": dataset,
        "human_trials": len(human),
        "model_images": len(model),
        "common_sources": len(common_sources),
        "matched_human": int(matched_human),
        "matched_model": int(matched_model),
        "unmatched_human": int(len(human) - matched_human),
        "unmatched_model": int(len(model) - matched_model),
        "human_match_rate": human_match_rate,
        "model_match_rate": model_match_rate,
        "group_match_rate": group_match_rate,
        "ambiguous_keys": int(ambiguous_keys)
    }

    return comparison


# Contrast veri setinin yeniden doğrulanması
contrast_model_df = prepare_image_metadata(
    "contrast",
    contrast_dir
)

contrast_comparison = validate_dataset(
    human_df,
    contrast_model_df,
    "contrast"
)

display(contrast_model_df.head())
