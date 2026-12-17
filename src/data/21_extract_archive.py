# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 42
from tqdm.auto import tqdm


def extract_dataset(archive_path, name):

    target_dir = IMAGE_DIR / name
    target_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(archive_path, "r:gz") as tar:

        members = [
            member for member in tar.getmembers()
            if member.isfile()
        ]

        missing_members = []

        # Mevcut dosyaların kontrolü
        for member in tqdm(
            members,
            desc=f"{name} — Dosya kontrolü"
        ):

            file_path = target_dir / member.name

            if (
                not file_path.is_file()
                or file_path.stat().st_size != member.size
            ):
                missing_members.append(member)

        existing_count = len(members) - len(missing_members)

        print(f"\nToplam dosya: {len(members)}")
        print(f"Mevcut dosya: {existing_count}")
        print(f"Eksik veya boyutu hatalı dosya: {len(missing_members)}")

        # Gereksiz arşiv çıkarma işlemini önleme
        if not missing_members:

            print(f"\n{name}: Tüm dosyalar zaten mevcut.")

            return target_dir

        # Yalnızca eksik veya boyutu hatalı dosyaları çıkarma
        for member in tqdm(
            missing_members,
            desc=f"{name} — Arşivden çıkarılıyor"
        ):

            tar.extract(
                member,
                path=target_dir,
                filter="data"
            )

    print(f"\n{name}: Arşiv çıkarma işlemi tamamlandı.")
    print("Kayıt konumu:", target_dir)

    return target_dir


contrast_dir = extract_dataset(
    contrast_archive,
    "contrast"
)
