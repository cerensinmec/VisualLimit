# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 2
# VisualLimit — Proje paketinin kurulumu

from pathlib import Path
import zipfile
import shutil
import subprocess
import sys
import torch

PACKAGE_URL = "https://drive.google.com/file/d/12XQmtujMilCH14tw4iqKoU_v3VmXI3oL/view?usp=sharing"

PACKAGE_PATH = Path("/content/VisualLimit_Package.zip")
PROJECT_DIR = Path(str(__import__("os").environ.get("VISUALLIMIT_PROJECT_DIR", "/content/drive/MyDrive/VisualLimit")))

required = [
    "references/model-vs-human/raw-data",
    "data/raw/images",
    "ai_evaluation/checkpoints/experiment_config.json",
    "final_evaluation/frozen_experiment_config.json",
    "adaptive_spectral_optimization/selectors"
]

if not all((PROJECT_DIR / x).exists() for x in required):

    if not PACKAGE_PATH.is_file():
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", "gdown"
        ])

        import gdown

        result = gdown.download(
            url=PACKAGE_URL,
            output=str(PACKAGE_PATH),
            fuzzy=True
        )

        if not result:
            raise RuntimeError("Proje paketi indirilemedi.")

    else:
        print("Mevcut ZIP dosyası kullanılacak.")

    destination = Path("/content/visuallimit_extracted")
    destination.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(PACKAGE_PATH) as archive:

        for member in archive.infolist():
            target = (destination / member.filename).resolve()

            if not target.is_relative_to(destination.resolve()):
                raise ValueError(
                    "Güvensiz arşiv yolu: " + member.filename
                )

        required_space = sum(
            m.file_size for m in archive.infolist()
        )

        if shutil.disk_usage(destination).free < required_space:
            raise RuntimeError("Yeterli disk alanı yok.")

        print("ZIP dosyası ayıklanıyor...")
        archive.extractall(destination)

    candidates = [destination] + [
        p for p in destination.rglob("*") if p.is_dir()
    ]

    source = next(
        (
            p for p in candidates
            if all((p / x).exists() for x in required)
        ),
        None
    )

    if source is None:
        raise FileNotFoundError(
            "Arşiv içerisinde gerekli proje klasörü bulunamadı."
        )

    print("Proje klasörü bulundu:", source)

    PROJECT_DIR.parent.mkdir(parents=True, exist_ok=True)

    shutil.copytree(
        source,
        PROJECT_DIR,
        dirs_exist_ok=True
    )

missing = [
    x for x in required
    if not (PROJECT_DIR / x).exists()
]

if missing:
    raise FileNotFoundError(f"Eksik bileşenler: {missing}")

print("\n" + "=" * 50)
print("VisualLimit kurulumu tamamlandı.")
print("Proje dizini:", PROJECT_DIR)
print("Gerekli bileşenler:", len(required), "/", len(required))
print("GPU erişilebilir:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Model hesaplamaları için GPU gereklidir.")

print("=" * 50)
