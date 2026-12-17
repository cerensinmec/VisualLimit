# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 40
with tarfile.open(contrast_archive, "r:gz") as tar:

    members = tar.getmembers()

    image_members = [
        member for member in members
        if member.isfile()
        and member.name.lower().endswith(
            (".png", ".jpg", ".jpeg")
        )
    ]

    print("Toplam arşiv elemanı:", len(members))
    print("Toplam görüntü:", len(image_members))

    print("\nİlk 10 görüntü yolu:")

    for member in image_members[:10]:
        print(member.name)
