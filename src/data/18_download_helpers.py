# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 36
import requests
import tarfile
from tqdm.auto import tqdm

BASE_URL = (
    "https://github.com/bethgelab/"
    "model-vs-human/releases/download/v0.1"
)

ARCHIVE_DIR = PROJECT_DIR / "data" / "archives"
IMAGE_DIR = PROJECT_DIR / "data" / "raw" / "images"

ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def download_dataset(name):

    url = f"{BASE_URL}/{name}.tar.gz"
    archive_path = ARCHIVE_DIR / f"{name}.tar.gz"
    temp_path = ARCHIVE_DIR / f"{name}.tar.gz.part"

    if archive_path.exists() and tarfile.is_tarfile(archive_path):
        print(f"{name}: Arşiv zaten mevcut.")
        return archive_path

    print(f"İndiriliyor: {name}")
    print("Kaynak:", url)

    with requests.get(
        url,
        stream=True,
        timeout=(30, 120)
    ) as response:

        response.raise_for_status()

        total_size = int(
            response.headers.get("content-length", 0)
        )

        with open(temp_path, "wb") as file:
            with tqdm(
                total=total_size or None,
                unit="B",
                unit_scale=True,
                desc=name
            ) as progress:

                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if chunk:
                        file.write(chunk)
                        progress.update(len(chunk))

    if not tarfile.is_tarfile(temp_path):
        raise ValueError("Geçersiz arşiv dosyası.")

    temp_path.replace(archive_path)

    print(f"\n{name} başarıyla indirildi.")
    print(
        f"Dosya boyutu: "
        f"{archive_path.stat().st_size / 1024**2:.2f} MB"
    )

    return archive_path
