# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 30
import re

print("Görüntü veri seti indirme kaynakları")
print("=" * 60)

for file in sorted(REPO_DIR.rglob("*.py")):

    content = file.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    urls = re.findall(
        r'https?://[^\s\'"<>]+',
        content
    )

    relevant_urls = [
        url for url in urls
        if any(
            keyword in url.lower()
            for keyword in [
                "dataset",
                "download",
                ".zip",
                ".tar",
                "bethgelab",
                "zenodo"
            ]
        )
    ]

    if relevant_urls:
        print(f"\nDosya: {file.relative_to(REPO_DIR)}")

        for url in sorted(set(relevant_urls)):
            print(url)
