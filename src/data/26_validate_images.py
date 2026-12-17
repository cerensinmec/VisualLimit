# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 52
import io
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm
from PIL import Image

# Kontrol ayarları
MAX_WORKERS = 4

CACHE_PATH = (
    PROJECT_DIR / "data" / "image_validation_cache.json"
)

CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

# Veri setlerinin eksiksiz olduğunu doğrulama
missing_datasets = (
    set(SELECTED_DATASETS) - set(dataset_metadata)
)

if missing_datasets:
    raise ValueError(
        f"Hazırlanamayan veri setleri: {sorted(missing_datasets)}"
    )

all_images_df = pd.concat(
    dataset_metadata.values(),
    ignore_index=True
)

# Önceki doğrulama sonuçlarını yükleme
cache = {}

if CACHE_PATH.exists():

    try:
        cache = json.loads(
            CACHE_PATH.read_text(encoding="utf-8")
        )

    except (json.JSONDecodeError, OSError):
        print("Önbellek okunamadı. Kontrol yeniden yapılacak.")


# Görüntü bütünlüğü kontrol fonksiyonu
def validate_image(path):

    try:
        file_path = Path(path)
        stat = file_path.stat()

        signature = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns
        }

        previous = cache.get(path, {})

        # Değişmeyen ve geçerli dosyaları tekrar okuma
        if (
            previous.get("signature") == signature
            and previous.get("is_valid") is True
        ):
            return path, previous, True

        # Google Drive'dan tek seferde okuma
        image_bytes = file_path.read_bytes()

        # Dosya bütünlüğü kontrolü
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.verify()

        # Piksel verisinin okunabilirlik kontrolü
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.load()

        result = {
            "signature": signature,
            "is_valid": True,
            "error": None
        }

    except Exception as error:

        result = {
            "signature": None,
            "is_valid": False,
            "error": str(error)
        }

    return path, result, False


# Paralel görüntü kontrolü
image_paths = all_images_df["image_path"].unique().tolist()

validation_records = {}
cached_count = 0

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:

    results = executor.map(
        validate_image,
        image_paths
    )

    for path, result, from_cache in tqdm(
        results,
        total=len(image_paths),
        desc="Görüntü bütünlüğü kontrolü"
    ):

        validation_records[path] = result
        cached_count += int(from_cache)


# Doğrulama sonuçlarını güvenli şekilde kaydetme
temp_path = CACHE_PATH.with_suffix(".tmp")

temp_path.write_text(
    json.dumps(
        validation_records,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

temp_path.replace(CACHE_PATH)


# Geçerli ve hatalı görüntülerin belirlenmesi
all_images_df["is_valid"] = all_images_df["image_path"].map(
    lambda path: validation_records[path]["is_valid"]
)

invalid_images = [
    {
        "image_path": path,
        "error": result["error"]
    }
    for path, result in validation_records.items()
    if not result["is_valid"]
]


# Veri kalitesi özet tablosu
summary_df = (
    all_images_df.groupby("dataset")
    .agg(
        total_images=("image_path", "size"),
        valid_images=("is_valid", "sum"),
        categories=("category", "nunique"),
        conditions=("condition_normalized", "nunique"),
        unique_sources=("source_id", "nunique")
    )
)

summary_df["invalid_images"] = (
    summary_df["total_images"]
    - summary_df["valid_images"]
)

summary_df["human_trials"] = (
    human_df.groupby("dataset").size()
)

summary_df = summary_df.reindex(SELECTED_DATASETS)


# Genel veri kalitesi raporu
print("\nVISUALLIMIT — Genel Veri Kalitesi Raporu")
print("=" * 60)

print("Toplam veri seti:", all_images_df["dataset"].nunique())
print("Toplam insan deney kaydı:", len(human_df))
print("Toplam model görüntüsü:", len(all_images_df))
print("Geçerli görüntü:", all_images_df["is_valid"].sum())
print("Hatalı görüntü:", len(invalid_images))

print(
    "Tekrarlanan görüntü yolu:",
    all_images_df["image_path"].duplicated().sum()
)

print("\nPerformans Özeti")
print("-" * 60)

print("Paralel iş parçacığı:", MAX_WORKERS)
print("Önbellekten doğrulanan:", cached_count)
print("Yeniden kontrol edilen:", len(image_paths) - cached_count)
print("Önbellek konumu:", CACHE_PATH)

display(summary_df)

if invalid_images:
    display(pd.DataFrame(invalid_images))
