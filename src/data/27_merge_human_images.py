# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 54
# Önceki doğrulama sonuçlarının kontrolü
if not all_datasets_validated:
    raise ValueError("Veri setlerinin eşleştirmesi tamamlanmadı.")

if not all_images_df["is_valid"].all():
    raise ValueError("Hatalı görüntüler mevcut.")


# 1. İnsan deney tablosu
human_trials_df = human_df.copy()

human_trials_df["source_id"] = (
    human_trials_df["imagename"]
    .str.extract(r"(n\d{8}_\d+)\.[^.]+$", expand=False)
)

human_trials_df["condition_normalized"] = (
    human_trials_df["condition"].map(normalize_condition)
)


# 2. Görüntü metadata tablosu
image_metadata_df = all_images_df.copy()

match_keys = [
    "dataset",
    "source_id",
    "condition_normalized",
    "category"
]

# Eşleştirme anahtarlarının doğrulanması
for frame in [human_trials_df, image_metadata_df]:

    if frame[match_keys].isna().any().any():
        raise ValueError("Eksik eşleştirme anahtarı bulundu.")

if image_metadata_df.duplicated(match_keys).any():
    raise ValueError("Tekrarlanan görüntü anahtarı bulundu.")

if image_metadata_df["image_path"].duplicated().any():
    raise ValueError("Tekrarlanan görüntü yolu bulundu.")


# 3. İnsan ve model görüntülerinin birleştirilmesi
matched_experiments_df = human_trials_df.merge(
    image_metadata_df,
    on=match_keys,
    how="left",
    suffixes=("_human", "_model"),
    validate="many_to_one",
    indicator=True
)

if len(matched_experiments_df) != len(human_trials_df):
    raise ValueError("Birleştirme sırasında kayıt sayısı değişti.")

if not matched_experiments_df["_merge"].eq("both").all():
    raise ValueError("Eşleşmeyen insan deney kayıtları mevcut.")

matched_experiments_df = (
    matched_experiments_df.drop(columns="_merge")
)


# 4. Görüntü bazlı insan performansı
human_image_performance_df = (
    matched_experiments_df
    .groupby(match_keys + ["image_path"], as_index=False)
    .agg(
        human_trials=("is_correct", "size"),
        correct_responses=("is_correct", "sum"),
        human_accuracy=("is_correct", "mean"),
        mean_rt=("rt", "mean"),
        median_rt=("rt", "median"),
        std_rt=("rt", "std"),
        valid_rt_count=("rt", "count"),
        unique_responses=("object_response", "nunique")
    )
)

human_image_performance_df["incorrect_responses"] = (
    human_image_performance_df["human_trials"]
    - human_image_performance_df["correct_responses"]
)

human_image_performance_df["human_accuracy_pct"] = (
    human_image_performance_df["human_accuracy"] * 100
)

human_image_performance_df["missing_rt_count"] = (
    human_image_performance_df["human_trials"]
    - human_image_performance_df["valid_rt_count"]
)


# Yanıt dağılımının hesaplanması
response_distribution = (
    matched_experiments_df
    .assign(
        response=lambda df: df["object_response"]
        .fillna("__missing__")
    )
    .groupby(match_keys + ["response"])
    .size()
    .reset_index(name="response_count")
)

response_distribution_df = (
    response_distribution
    .pivot(
        index=match_keys,
        columns="response",
        values="response_count"
    )
    .fillna(0)
    .astype(int)
    .add_prefix("response_count_")
    .reset_index()
)

human_image_performance_df = (
    human_image_performance_df.merge(
        response_distribution_df,
        on=match_keys,
        validate="one_to_one"
    )
)

# %% Original notebook cell 55
# 5. Nihai veri kalitesi raporu
data_quality_report_df = (
    summary_df.reset_index()
    .merge(
        validation_summary_df,
        on=["dataset", "human_trials"],
        validate="one_to_one"
    )
)


# 6. Nihai tutarlılık kontrolleri
if len(human_image_performance_df) != len(image_metadata_df):
    raise ValueError("Görüntü bazlı performans tablosu eksik.")

if human_image_performance_df["human_trials"].sum() != len(human_df):
    raise ValueError("İnsan deney kayıtlarında kayıp oluştu.")

if not human_image_performance_df["human_trials"].eq(4).all():
    raise ValueError("Beklenmeyen görüntü başına yanıt sayısı.")

if (
    human_image_performance_df["correct_responses"].sum()
    != human_df["is_correct"].sum()
):
    raise ValueError("Doğru yanıt sayısında tutarsızlık oluştu.")


# Genel sonuçlar
print("VISUALLIMIT — Nihai Analiz Tabloları")
print("=" * 60)

tables = {
    "İnsan deney kayıtları": human_trials_df,
    "Görüntü metadata": image_metadata_df,
    "Eşleştirilmiş deneyler": matched_experiments_df,
    "Görüntü bazlı insan performansı": human_image_performance_df,
    "Veri kalitesi raporu": data_quality_report_df
}

for name, frame in tables.items():
    print(f"{name}: {frame.shape[0]} satır, {frame.shape[1]} sütun")

print("\nGenel insan doğruluğu:")
print(f"%{human_trials_df['is_correct'].mean() * 100:.2f}")

print("\nGörüntü başına insan yanıtı dağılımı:")
display(
    human_image_performance_df["human_trials"]
    .value_counts()
    .sort_index()
)

print("\nGörüntü bazlı insan performansı:")
display(human_image_performance_df.head())

print("\nNihai veri kalitesi raporu:")
display(data_quality_report_df)

print("\nBAŞARILI: Tüm analiz tabloları oluşturuldu.")
