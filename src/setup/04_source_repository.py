# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 8
import subprocess

REPO_DIR = PROJECT_DIR / "references" / "model-vs-human"

if not REPO_DIR.exists():
    subprocess.run(
        [
            "git", "clone",
            "https://github.com/bethgelab/model-vs-human.git",
            str(REPO_DIR)
        ],
        check=True
    )
    print("Kaynak dosyaları indirildi.")
else:
    print("Kaynak dosyaları zaten mevcut.")

print("\nDepo içeriği:")

for item in sorted(REPO_DIR.iterdir()):
    print(item.name)
