# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 32
for file in sorted(REPO_DIR.rglob("*.py")):

    if "download" in file.name.lower():

        print("\nDosya:", file.relative_to(REPO_DIR))
        print("=" * 60)

        print(
            file.read_text(
                encoding="utf-8",
                errors="ignore"
            )
        )
