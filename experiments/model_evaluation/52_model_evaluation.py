# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 284
# ============================================================
# AI MODEL EVALUATION ENVIRONMENT
# ============================================================

import torch
import torchvision

from torchvision import models
from pathlib import Path
from importlib.metadata import version

# ------------------------------------------------------------
# 1. REPRODUCIBILITY
# ------------------------------------------------------------

AI_SEED = 42

torch.manual_seed(AI_SEED)
np.random.seed(AI_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(AI_SEED)

AI_DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

# ------------------------------------------------------------
# 2. OUTPUT DIRECTORIES
# ------------------------------------------------------------

AI_DIR = PROJECT_DIR / "ai_evaluation"

AI_PREDICTION_DIR = AI_DIR / "predictions"
AI_TABLE_DIR = AI_DIR / "tables"
AI_FIGURE_DIR = AI_DIR / "figures"
AI_METADATA_DIR = AI_DIR / "metadata"

for directory in [
    AI_DIR,
    AI_PREDICTION_DIR,
    AI_TABLE_DIR,
    AI_FIGURE_DIR,
    AI_METADATA_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

# ------------------------------------------------------------
# 3. BENCHMARK VALIDATION
# ------------------------------------------------------------

ai_benchmark_df = ip_benchmark_df.copy()

AI_CATEGORIES = sorted(
    ai_benchmark_df["category"].unique()
)

AI_CHANCE_LEVEL = 1 / len(AI_CATEGORIES)

assert len(ai_benchmark_df) == 7360

assert len(AI_CATEGORIES) == 16

assert not ai_benchmark_df.duplicated(
    IP_KEYS
).any()

assert ai_benchmark_df[
    "human_trials"
].sum() == 29440

assert ai_benchmark_df[
    "correct_responses"
].sum() == 17069

assert ai_benchmark_df[
    "image_path"
].notna().all()

# ------------------------------------------------------------
# 4. MODEL CONFIGURATIONS
# ------------------------------------------------------------

AI_MODEL_CONFIGS = {

    "resnet50": {
        "architecture": "CNN",
        "builder": models.resnet50,
        "weights": (
            models.ResNet50_Weights.IMAGENET1K_V2
        )
    },

    "efficientnet_b0": {
        "architecture": "CNN",
        "builder": models.efficientnet_b0,
        "weights": (
            models.EfficientNet_B0_Weights.IMAGENET1K_V1
        )
    },

    "convnext_tiny": {
        "architecture": "Modern CNN",
        "builder": models.convnext_tiny,
        "weights": (
            models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        )
    },

    "vit_b_16": {
        "architecture": "Vision Transformer",
        "builder": models.vit_b_16,
        "weights": (
            models.ViT_B_16_Weights.IMAGENET1K_V1
        )
    },

    "swin_t": {
        "architecture": "Hierarchical Transformer",
        "builder": models.swin_t,
        "weights": (
            models.Swin_T_Weights.IMAGENET1K_V1
        )
    }
}

# ------------------------------------------------------------
# 5. MODEL METADATA
# ------------------------------------------------------------

ai_model_records = []

for model_name, config in AI_MODEL_CONFIGS.items():

    weights = config["weights"]
    metadata = weights.meta

    assert len(metadata["categories"]) == 1000

    preprocessing = weights.transforms()

    ai_model_records.append({

        "model": model_name,

        "architecture": config["architecture"],

        "weights": str(weights),

        "pretraining_dataset": "ImageNet-1K",

        "output_classes": len(
            metadata["categories"]
        ),

        "parameters": metadata.get(
            "num_params"
        ),

        "imagenet_top1_pct": (
            metadata.get("_metrics", {})
            .get("ImageNet-1K", {})
            .get("acc@1")
        ),

        "resize_size": str(
            preprocessing.resize_size
        ),

        "crop_size": str(
            preprocessing.crop_size
        ),

        "interpolation": str(
            preprocessing.interpolation
        )
    })

ai_model_metadata_df = pd.DataFrame(
    ai_model_records
)

ai_model_metadata_df.to_csv(
    AI_METADATA_DIR / "model_configurations.csv",
    index=False
)

# ------------------------------------------------------------
# 6. ORIGINAL CATEGORY MAPPING DISCOVERY
# ------------------------------------------------------------

assert REPO_DIR.is_dir()

mapping_candidates = []

for file in sorted(
    REPO_DIR.rglob("*.py")
):

    if ".git" in file.parts:
        continue

    content = file.read_text(
        encoding="utf-8",
        errors="replace"
    )

    keywords = [
        "imagenet16",
        "imagenet_16",
        "imagenet1000",
        "imagenet_1000",
        "class_mapping",
        "category_mapping"
    ]

    matches = [
        keyword
        for keyword in keywords
        if keyword in content.lower()
    ]

    if matches:

        mapping_candidates.append({
            "file": str(
                file.relative_to(REPO_DIR)
            ),
            "matched_keywords": ", ".join(matches)
        })

mapping_candidates_df = pd.DataFrame(
    mapping_candidates
)

# ------------------------------------------------------------
# 7. ENVIRONMENT SUMMARY
# ------------------------------------------------------------

print("=" * 65)
print("AI MODEL EVALUATION ENVIRONMENT")
print("=" * 65)

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Device:", AI_DEVICE)
print("CUDA available:", torch.cuda.is_available())

print("\nBenchmark images:", len(ai_benchmark_df))
print("Human trials:", 29440)
print("Target categories:", len(AI_CATEGORIES))
print("Chance accuracy:", AI_CHANCE_LEVEL)

print("\nCategories:")
print(AI_CATEGORIES)

print("\nSelected models:", len(AI_MODEL_CONFIGS))

display(ai_model_metadata_df)

print("\nOriginal category mapping candidates:")

display(mapping_candidates_df)

print("\nModel weights downloaded: 0")
print("Model inference performed: 0")

print("\nAI EVALUATION ENVIRONMENT READY")

# %% Original notebook cell 286
# ============================================================
# ORIGINAL CATEGORY MAPPING SOURCE DISCOVERY
# ============================================================

import subprocess
import re

# ------------------------------------------------------------
# 1. REPOSITORY VALIDATION
# ------------------------------------------------------------

assert REPO_DIR.is_dir()

repo_commit = subprocess.check_output(
    ["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"],
    text=True
).strip()

print("Repository:", REPO_DIR)
print("Commit:", repo_commit)

tracked_files = subprocess.check_output(
    ["git", "-C", str(REPO_DIR), "ls-files"],
    text=True
).splitlines()

source_files = [
    path for path in tracked_files
    if path.endswith(".py")
]

print("Tracked files:", len(tracked_files))
print("Python source files:", len(source_files))

# ------------------------------------------------------------
# 2. MAPPING FILE DISCOVERY
# ------------------------------------------------------------

mapping_pattern = re.compile(
    r"mapping|imagenet|categor|decision|prediction|"
    r"wordnet|synset|class.?index|label",
    re.IGNORECASE
)

candidate_paths = [
    path for path in tracked_files
    if mapping_pattern.search(path)
]

print("\nPotential mapping files:")

for path in candidate_paths[:100]:
    print(path)

# ------------------------------------------------------------
# 3. SEARCH SOURCE CODE
# ------------------------------------------------------------

search_pattern = re.compile(
    r"class.*mapping|class.*decision|"
    r"human.*categor|imagenet.*categor|"
    r"probabilit.*categor|"
    r"WordNet|synset|"
    r"airplane|elephant|"
    r"16.?class|1000.?class",
    re.IGNORECASE
)

mapping_source_records = []

for relative_path in source_files:

    file = REPO_DIR / relative_path

    if not file.is_file():
        continue

    lines = file.read_text(
        encoding="utf-8",
        errors="replace"
    ).splitlines()

    for line_number, line in enumerate(lines, 1):

        if search_pattern.search(line):

            mapping_source_records.append({
                "file": relative_path,
                "line_number": line_number,
                "source": line.strip()[:350]
            })

mapping_source_df = pd.DataFrame(
    mapping_source_records,
    columns=["file", "line_number", "source"]
)

print("\nMatching source lines:",
      len(mapping_source_df))

if not mapping_source_df.empty:

    display(
        mapping_source_df
        .groupby("file")
        .size()
        .sort_values(ascending=False)
        .rename("matches")
        .to_frame()
        .head(30)
    )

    display(mapping_source_df.head(80))

else:
    print("No matching Python source found.")

# ------------------------------------------------------------
# 4. SAVE DISCOVERY RESULTS
# ------------------------------------------------------------

mapping_source_df.to_csv(
    AI_METADATA_DIR / "mapping_source_discovery.csv",
    index=False
)

print("\nCATEGORY MAPPING DISCOVERY COMPLETED")

# %% Original notebook cell 288
# ============================================================
# SOURCE-GROUPED TRAIN VALIDATION TEST SPLIT
# ============================================================

from sklearn.model_selection import train_test_split

SPLIT_SEED = 42

split_df = ai_benchmark_df.copy()

required_split_columns = [
    "source_id",
    "category",
    "dataset",
    "condition_normalized"
]

assert set(required_split_columns).issubset(
    split_df.columns
)

assert not split_df[
    required_split_columns
].isna().any().any()

# ------------------------------------------------------------
# 1. SOURCE IDENTITY VALIDATION
# ------------------------------------------------------------

source_category_counts = (
    split_df.groupby("source_id")["category"]
    .nunique()
)

assert source_category_counts.eq(1).all(), (
    "A source ID is associated with multiple categories."
)

source_groups_df = (
    split_df[["source_id", "category"]]
    .drop_duplicates()
    .sort_values("source_id")
    .reset_index(drop=True)
)

assert source_groups_df["source_id"].is_unique

print("Unique source images:", len(source_groups_df))

# ------------------------------------------------------------
# 2. STRATIFIED SOURCE-LEVEL SPLIT
# ------------------------------------------------------------

train_sources, remaining_sources = train_test_split(
    source_groups_df,
    test_size=0.30,
    random_state=SPLIT_SEED,
    stratify=source_groups_df["category"]
)

validation_sources, test_sources = train_test_split(
    remaining_sources,
    test_size=0.50,
    random_state=SPLIT_SEED,
    stratify=remaining_sources["category"]
)

source_assignment_df = pd.concat([
    train_sources.assign(split="train"),
    validation_sources.assign(split="validation"),
    test_sources.assign(split="test")
], ignore_index=True)

assert source_assignment_df["source_id"].is_unique

# ------------------------------------------------------------
# 3. ASSIGN ALL DISTORTED VERSIONS
# ------------------------------------------------------------

ai_split_df = split_df.merge(
    source_assignment_df[["source_id", "split"]],
    on="source_id",
    how="left",
    validate="many_to_one"
)

assert len(ai_split_df) == 7360
assert ai_split_df["split"].notna().all()

assert not ai_split_df.duplicated(IP_KEYS).any()

# ------------------------------------------------------------
# 4. DATA LEAKAGE VALIDATION
# ------------------------------------------------------------

source_sets = {
    split_name: set(
        ai_split_df.loc[
            ai_split_df["split"].eq(split_name),
            "source_id"
        ]
    )
    for split_name in [
        "train",
        "validation",
        "test"
    ]
}

assert source_sets["train"].isdisjoint(
    source_sets["validation"]
)

assert source_sets["train"].isdisjoint(
    source_sets["test"]
)

assert source_sets["validation"].isdisjoint(
    source_sets["test"]
)

assert (
    ai_split_df.groupby("source_id")["split"]
    .nunique()
    .eq(1)
    .all()
)

assert ai_split_df["human_trials"].sum() == 29440

assert ai_split_df["correct_responses"].sum() == 17069

# ------------------------------------------------------------
# 5. SPLIT DISTRIBUTION
# ------------------------------------------------------------

SPLIT_ORDER = ["train", "validation", "test"]

ai_split_summary_df = (
    ai_split_df.groupby("split")
    .agg(
        images=("source_id", "size"),
        unique_sources=("source_id", "nunique"),
        categories=("category", "nunique"),
        datasets=("dataset", "nunique"),
        human_trials=("human_trials", "sum"),
        correct_responses=("correct_responses", "sum")
    )
    .reindex(SPLIT_ORDER)
)

ai_split_summary_df["image_ratio_pct"] = (
    ai_split_summary_df["images"] / len(ai_split_df)
    * 100
)

ai_split_summary_df["human_accuracy_pct"] = (
    ai_split_summary_df["correct_responses"]
    / ai_split_summary_df["human_trials"]
    * 100
)

display(ai_split_summary_df.round(3))

# ------------------------------------------------------------
# 6. CATEGORY AND CONDITION COVERAGE
# ------------------------------------------------------------

split_category_distribution_df = pd.crosstab(
    ai_split_df["category"],
    ai_split_df["split"]
).reindex(columns=SPLIT_ORDER, fill_value=0)

split_condition_distribution_df = pd.crosstab(
    [
        ai_split_df["dataset"],
        ai_split_df["condition_normalized"]
    ],
    ai_split_df["split"]
).reindex(columns=SPLIT_ORDER, fill_value=0)

assert split_category_distribution_df.gt(0).all().all()

missing_condition_coverage = (
    split_condition_distribution_df[
        split_condition_distribution_df.eq(0).any(axis=1)
    ]
)

print("\nCategory distribution:")

display(split_category_distribution_df)

print("\nCondition distribution:")

display(split_condition_distribution_df)

print(
    "Conditions with incomplete split coverage:",
    len(missing_condition_coverage)
)

# ------------------------------------------------------------
# 7. SAVE SPLIT MANIFEST
# ------------------------------------------------------------

source_assignment_df.to_csv(
    AI_METADATA_DIR / "source_split_assignment.csv",
    index=False
)

ai_split_df[
    IP_KEYS + ["split"]
].to_csv(
    AI_METADATA_DIR / "image_split_manifest.csv",
    index=False
)

ai_split_summary_df.to_csv(
    AI_TABLE_DIR / "split_summary.csv"
)

split_category_distribution_df.to_csv(
    AI_TABLE_DIR / "split_category_distribution.csv"
)

split_condition_distribution_df.to_csv(
    AI_TABLE_DIR / "split_condition_distribution.csv"
)

print("\n" + "=" * 65)
print("SOURCE-GROUPED SPLIT VALIDATION")
print("=" * 65)

print("Seed:", SPLIT_SEED)
print("Train-validation overlap: 0")
print("Train-test overlap: 0")
print("Validation-test overlap: 0")
print("All source groups preserved: PASSED")
print("All images preserved: PASSED")
print("All human trials preserved: PASSED")

print("\nDATA SPLIT COMPLETED")

# %% Original notebook cell 290
# ============================================================
# ORIGINAL DECISION MAPPING INSPECTION
# ============================================================

mapping_files = [
    "modelvshuman/datasets/decision_mappings.py",
    "modelvshuman/helper/human_categories.py",
    "modelvshuman/helper/wordnet_functions.py",
    "modelvshuman/helper/categories.txt",
    "modelvshuman/evaluation/imagenet_labels.txt"
]

mapping_file_records = []

for relative_path in mapping_files:

    path = REPO_DIR / relative_path

    assert path.is_file(), (
        f"Required mapping file not found: {path}"
    )

    content = path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    lines = content.splitlines()

    mapping_file_records.append({
        "file": relative_path,
        "lines": len(lines),
        "size_bytes": path.stat().st_size
    })

    print("\n" + "=" * 80)
    print(relative_path)
    print("=" * 80)

    if path.suffix == ".py":

        # Inspect complete original Python source.

        for number, line in enumerate(lines, 1):
            print(f"{number:04d} | {line}")

    else:

        # Inspect the structure and representative
        # entries of category and label files.

        print("Total lines:", len(lines))

        for number, line in enumerate(lines[:25], 1):
            print(f"{number:04d} | {line}")

        if len(lines) > 25:
            print("\nLast 5 lines:")

            for number, line in enumerate(
                lines[-5:],
                len(lines) - 4
            ):
                print(f"{number:04d} | {line}")


mapping_file_summary_df = pd.DataFrame(
    mapping_file_records
)

display(mapping_file_summary_df)

print("\nOriginal repository commit:", repo_commit)
print("Required mapping files found:", len(mapping_files))
print("Model inference performed: 0")

print("\nSOURCE INSPECTION COMPLETED")

# %% Original notebook cell 292
# ============================================================
# IMAGENET TO 16 HUMAN CATEGORIES MAPPING
# ============================================================

import ast
import hashlib
import json

# ------------------------------------------------------------
# 1. READ ORIGINAL CATEGORY DEFINITIONS
# ------------------------------------------------------------

human_categories_path = (
    REPO_DIR
    / "modelvshuman"
    / "helper"
    / "human_categories.py"
)

imagenet_categories_path = (
    REPO_DIR
    / "modelvshuman"
    / "helper"
    / "categories.txt"
)

assert human_categories_path.is_file()
assert imagenet_categories_path.is_file()

mapping_source = human_categories_path.read_text(
    encoding="utf-8"
)

mapping_ast = ast.parse(mapping_source)

human_category_class = next(
    node
    for node in mapping_ast.body
    if isinstance(node, ast.ClassDef)
    and node.name == "HumanCategories"
)

# Read original index lists without importing
# the entire repository or executing its source.

AI_CATEGORY_MAPPING = {}

for node in human_category_class.body:

    if not isinstance(node, ast.Assign):
        continue

    for target in node.targets:

        if (
            isinstance(target, ast.Name)
            and target.id.endswith("_indices")
        ):

            category = target.id.removesuffix(
                "_indices"
            )

            indices = ast.literal_eval(
                node.value
            )

            AI_CATEGORY_MAPPING[category] = indices

AI_CATEGORY_ORDER = sorted(
    AI_CATEGORY_MAPPING
)

assert len(AI_CATEGORY_MAPPING) == 16

assert set(AI_CATEGORY_ORDER) == set(
    AI_CATEGORIES
)

# ------------------------------------------------------------
# 2. VALIDATE ORIGINAL IMAGENET INDICES
# ------------------------------------------------------------

imagenet_lines = (
    imagenet_categories_path
    .read_text(encoding="utf-8")
    .splitlines()
)

assert len(imagenet_lines) == 1000

imagenet_wnids = [
    line.split(maxsplit=1)[0]
    for line in imagenet_lines
]

imagenet_original_labels = [
    line.split(maxsplit=1)[1]
    for line in imagenet_lines
]

assert len(set(imagenet_wnids)) == 1000

all_mapped_indices = []

mapping_records = []

for category in AI_CATEGORY_ORDER:

    indices = AI_CATEGORY_MAPPING[category]

    assert len(indices) > 0

    assert len(indices) == len(set(indices))

    assert all(
        isinstance(i, int)
        and 0 <= i < 1000
        for i in indices
    )

    all_mapped_indices.extend(indices)

    for index in indices:

        mapping_records.append({

            "human_category": category,

            "imagenet_index": index,

            "wnid": imagenet_wnids[index],

            "original_imagenet_label":
                imagenet_original_labels[index],

            "torchvision_label":
                AI_MODEL_CONFIGS["resnet50"][
                    "weights"
                ].meta["categories"][index]
        })

# Original categories must not overlap.

assert len(all_mapped_indices) == len(
    set(all_mapped_indices)
)

ai_mapping_df = pd.DataFrame(
    mapping_records
)

# ------------------------------------------------------------
# 3. VALIDATE MODEL CLASS ORDER CONSISTENCY
# ------------------------------------------------------------

reference_labels = list(
    AI_MODEL_CONFIGS["resnet50"][
        "weights"
    ].meta["categories"]
)

for model_name, config in AI_MODEL_CONFIGS.items():

    model_labels = list(
        config["weights"].meta["categories"]
    )

    assert len(model_labels) == 1000

    assert model_labels == reference_labels, (
        f"Class order mismatch: {model_name}"
    )

print("Model class order consistency: PASSED")

# ------------------------------------------------------------
# 4. CREATE CATEGORY AGGREGATION MATRIX
# ------------------------------------------------------------

AI_MAPPING_MATRIX = np.zeros(
    (1000, 16),
    dtype=np.float64
)

for category_index, category in enumerate(
    AI_CATEGORY_ORDER
):

    indices = AI_CATEGORY_MAPPING[category]

    AI_MAPPING_MATRIX[
        indices,
        category_index
    ] = 1.0 / len(indices)

assert np.allclose(
    AI_MAPPING_MATRIX.sum(axis=0),
    1.0
)

assert np.isfinite(
    AI_MAPPING_MATRIX
).all()

# ------------------------------------------------------------
# 5. REFERENCE IMPLEMENTATION
# ------------------------------------------------------------

def original_category_scores(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    return np.stack(
        [
            probabilities[
                ...,
                AI_CATEGORY_MAPPING[category]
            ].mean(axis=-1)

            for category in AI_CATEGORY_ORDER
        ],
        axis=-1
    )


def original_category_ranking(probabilities):

    scores = original_category_scores(
        probabilities
    )

    # Preserve the original repository's
    # descending argsort decision rule.

    sorted_indices = np.flip(
        np.argsort(scores, axis=-1),
        axis=-1
    )

    return np.take(
        np.asarray(AI_CATEGORY_ORDER),
        sorted_indices
    )

# ------------------------------------------------------------
# 6. VECTORIZED CATEGORY AGGREGATION
# ------------------------------------------------------------

def aggregate_imagenet_probabilities(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    if probabilities.ndim not in (1, 2):

        raise ValueError(
            "Expected shape (1000,) or (N, 1000)."
        )

    if probabilities.shape[-1] != 1000:

        raise ValueError(
            "Expected 1000 ImageNet probabilities."
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Probabilities contain NaN or infinity."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    if not np.allclose(
        probabilities.sum(axis=-1),
        1.0,
        atol=1e-6,
        rtol=1e-6
    ):

        raise ValueError(
            "ImageNet probabilities must sum to one."
        )

    return probabilities @ AI_MAPPING_MATRIX


def predict_human_categories(probabilities):

    scores = aggregate_imagenet_probabilities(
        probabilities
    )

    # Use the reference implementation for
    # ranking to preserve original tie behavior.

    ranking = original_category_ranking(
        probabilities
    )

    return ranking[..., 0], scores

# ------------------------------------------------------------
# 7. PYTORCH LOGIT CONVERSION
# ------------------------------------------------------------

def logits_to_human_categories(logits):

    assert isinstance(logits, torch.Tensor)

    assert logits.ndim == 2

    assert logits.shape[1] == 1000

    probabilities = torch.softmax(
        logits.float(),
        dim=1
    ).detach().cpu().numpy()

    predictions, scores = (
        predict_human_categories(
            probabilities
        )
    )

    return predictions, scores

# ------------------------------------------------------------
# 8. SYNTHETIC UNIT TESTS
# ------------------------------------------------------------

mapping_test_records = []


def register_mapping_test(name, passed):

    mapping_test_records.append({
        "test": name,
        "passed": bool(passed)
    })

    assert passed, f"Test failed: {name}"


# Test A: Every mapped ImageNet class must
# predict its corresponding human category.

for category in AI_CATEGORY_ORDER:

    for index in AI_CATEGORY_MAPPING[category]:

        probabilities = np.zeros(
            1000,
            dtype=np.float64
        )

        probabilities[index] = 1.0

        prediction, scores = (
            predict_human_categories(
                probabilities
            )
        )

        register_mapping_test(
            f"One-hot {category}: {index}",
            prediction == category
        )


# Test B: Random probability distributions.

mapping_rng = np.random.default_rng(42)

random_probabilities = mapping_rng.dirichlet(
    np.ones(1000),
    size=256
)

reference_scores = original_category_scores(
    random_probabilities
)

optimized_scores = (
    aggregate_imagenet_probabilities(
        random_probabilities
    )
)

register_mapping_test(
    "Reference score equivalence",
    np.allclose(
        reference_scores,
        optimized_scores,
        atol=1e-12,
        rtol=1e-12
    )
)

reference_predictions = (
    original_category_ranking(
        random_probabilities
    )[:, 0]
)

optimized_predictions, _ = (
    predict_human_categories(
        random_probabilities
    )
)

register_mapping_test(
    "Reference prediction equivalence",
    np.array_equal(
        reference_predictions,
        optimized_predictions
    )
)


# Test C: Uniform distribution.

uniform_probabilities = np.full(
    1000,
    1 / 1000
)

uniform_scores = (
    aggregate_imagenet_probabilities(
        uniform_probabilities
    )
)

register_mapping_test(
    "Uniform category scores",
    np.allclose(
        uniform_scores,
        1 / 1000
    )
)


# Test D: Probability outside mapped categories.

unmapped_index = next(
    i for i in range(1000)
    if i not in all_mapped_indices
)

unmapped_probabilities = np.zeros(1000)

unmapped_probabilities[unmapped_index] = 1.0

unmapped_scores = (
    aggregate_imagenet_probabilities(
        unmapped_probabilities
    )
)

register_mapping_test(
    "Unmapped class produces zero category scores",
    np.allclose(
        unmapped_scores,
        0
    )
)


# Test E: PyTorch batch conversion.

test_logits = torch.randn(
    8, 1000,
    generator=torch.Generator().manual_seed(42)
)

test_predictions, test_scores = (
    logits_to_human_categories(
        test_logits
    )
)

register_mapping_test(
    "PyTorch batch output shape",
    test_scores.shape == (8, 16)
)

register_mapping_test(
    "Valid predicted categories",
    set(test_predictions).issubset(
        AI_CATEGORY_ORDER
    )
)


# Test F: Invalid input rejection.

invalid_inputs = {

    "Wrong class count":
        np.ones(999) / 999,

    "Invalid probability sum":
        np.ones(1000),

    "Negative probability":
        np.full(1000, -0.001),

    "Non-finite probability":
        np.full(1000, np.nan)
}

for name, invalid_input in invalid_inputs.items():

    rejected = False

    try:

        aggregate_imagenet_probabilities(
            invalid_input
        )

    except ValueError:

        rejected = True

    register_mapping_test(
        name,
        rejected
    )

# ------------------------------------------------------------
# 9. SAVE MAPPING AND TEST RESULTS
# ------------------------------------------------------------

mapping_test_df = pd.DataFrame(
    mapping_test_records
)

mapping_summary_df = (
    ai_mapping_df
    .groupby("human_category")
    .agg(
        imagenet_classes=(
            "imagenet_index", "size"
        )
    )
    .reindex(AI_CATEGORY_ORDER)
)

mapping_metadata = {

    "repository_commit": repo_commit,

    "aggregation": "arithmetic_mean",

    "input_classes": 1000,

    "output_categories": 16,

    "mapped_imagenet_classes":
        len(all_mapped_indices),

    "unmapped_imagenet_classes":
        1000 - len(all_mapped_indices),

    "category_order": AI_CATEGORY_ORDER,

    "source_sha256": hashlib.sha256(
        mapping_source.encode("utf-8")
    ).hexdigest(),

    "category_scores_are_normalized":
        False,

    "tests_passed": int(
        mapping_test_df["passed"].sum()
    ),

    "tests_total": len(mapping_test_df)
}

ai_mapping_df.to_csv(
    AI_METADATA_DIR / "imagenet_category_mapping.csv",
    index=False
)

mapping_summary_df.to_csv(
    AI_METADATA_DIR / "category_mapping_summary.csv"
)

mapping_test_df.to_csv(
    AI_METADATA_DIR / "category_mapping_tests.csv",
    index=False
)

with open(
    AI_METADATA_DIR / "category_mapping_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        mapping_metadata,
        file,
        indent=2
    )

np.save(
    AI_METADATA_DIR / "category_mapping_matrix.npy",
    AI_MAPPING_MATRIX
)

# ------------------------------------------------------------
# 10. FINAL SUMMARY
# ------------------------------------------------------------

display(mapping_summary_df)

print("\nRepresentative ImageNet mappings:")

display(
    ai_mapping_df.groupby(
        "human_category"
    ).head(2)
)

print("\n" + "=" * 65)
print("CATEGORY MAPPING VALIDATION")
print("=" * 65)

print("Original ImageNet classes: 1000")
print("Human categories:", len(AI_CATEGORY_ORDER))

print(
    "Mapped ImageNet classes:",
    len(all_mapped_indices)
)

print(
    "Unmapped ImageNet classes:",
    1000 - len(all_mapped_indices)
)

print(
    "Overlapping class indices:",
    len(all_mapped_indices)
    - len(set(all_mapped_indices))
)

print("Aggregation method: Arithmetic mean")

print(
    "Tests passed:",
    mapping_test_df["passed"].sum(),
    "/",
    len(mapping_test_df)
)

print(
    "Tests failed:",
    (~mapping_test_df["passed"]).sum()
)

print("Models validated:", len(AI_MODEL_CONFIGS))
print("Model weights downloaded: 0")

print("\nCATEGORY MAPPING READY")

# %% Original notebook cell 294
# ============================================================
# AI EVALUATION CHECKPOINT PREPARATION
# ============================================================

import hashlib
import json
import time

checkpoint_start = time.perf_counter()

AI_CHECKPOINT_DIR = AI_DIR / "checkpoints"

AI_CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ------------------------------------------------------------
# 1. BENCHMARK AND SPLIT VALIDATION
# ------------------------------------------------------------

assert len(ai_benchmark_df) == 7360
assert len(ai_split_df) == 7360

assert not ai_split_df.duplicated(
    IP_KEYS
).any()

assert ai_split_df["split"].notna().all()

assert set(ai_split_df["split"]) == {
    "train", "validation", "test"
}

assert ai_split_df["human_trials"].sum() == 29440

assert ai_split_df["correct_responses"].sum() == 17069

assert (
    ai_split_df.groupby("source_id")["split"]
    .nunique()
    .eq(1)
    .all()
)

assert len(AI_MODEL_CONFIGS) == 5
assert len(AI_CATEGORY_MAPPING) == 16

assert mapping_test_df["passed"].all()

# ------------------------------------------------------------
# 2. SAVE BENCHMARK TABLES
# ------------------------------------------------------------

ai_checkpoint_tables = {

    "ai_benchmark": ai_benchmark_df,

    "ai_split": ai_split_df,

    "source_assignment": source_assignment_df,

    "model_metadata": ai_model_metadata_df,

    "category_mapping": ai_mapping_df,

    "mapping_tests": mapping_test_df
}

checkpoint_records = []

for name, dataframe in ai_checkpoint_tables.items():

    path = AI_CHECKPOINT_DIR / f"{name}.parquet"

    dataframe.to_parquet(
        path,
        index=False,
        engine="pyarrow",
        compression="snappy"
    )

    restored = pd.read_parquet(path)

    pd.testing.assert_frame_equal(
        dataframe.reset_index(drop=True),
        restored.reset_index(drop=True),
        check_dtype=True,
        check_exact=True
    )

    file_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    checkpoint_records.append({

        "file": path.name,

        "rows": len(dataframe),

        "columns": len(dataframe.columns),

        "size_mb": (
            path.stat().st_size / 1024**2
        ),

        "sha256": file_hash,

        "validation": "PASSED"
    })

# ------------------------------------------------------------
# 3. SAVE CATEGORY MAPPING MATRIX
# ------------------------------------------------------------

matrix_path = (
    AI_CHECKPOINT_DIR
    / "category_mapping_matrix.npy"
)

np.save(
    matrix_path,
    AI_MAPPING_MATRIX
)

restored_matrix = np.load(
    matrix_path,
    allow_pickle=False
)

assert restored_matrix.shape == (1000, 16)

np.testing.assert_array_equal(
    restored_matrix,
    AI_MAPPING_MATRIX
)

checkpoint_records.append({

    "file": matrix_path.name,

    "rows": 1000,

    "columns": 16,

    "size_mb": (
        matrix_path.stat().st_size / 1024**2
    ),

    "sha256": hashlib.sha256(
        matrix_path.read_bytes()
    ).hexdigest(),

    "validation": "PASSED"
})

# ------------------------------------------------------------
# 4. SAVE EXPERIMENT CONFIGURATION
# ------------------------------------------------------------

ai_experiment_config = {

    "checkpoint_version": "1.0",

    "project_directory": str(PROJECT_DIR),

    "repository_directory": str(REPO_DIR),

    "repository_commit": repo_commit,

    "image_count": 7360,

    "human_trial_count": 29440,

    "human_correct_responses": 17069,

    "identity_columns": list(IP_KEYS),

    "category_order": list(AI_CATEGORY_ORDER),

    "category_mapping": {

        category: [
            int(index) for index in indices
        ]

        for category, indices
        in AI_CATEGORY_MAPPING.items()
    },

    "aggregation_method": "arithmetic_mean",

    "chance_level": float(AI_CHANCE_LEVEL),

    "split_seed": int(SPLIT_SEED),

    "inference_seed": int(AI_SEED),

    "optimization_seeds": [42, 123, 2026],

    "models": {

        name: {

            "architecture":
                config["architecture"],

            "builder":
                config["builder"].__name__,

            "weights_enum":
                type(config["weights"]).__name__,

            "weights_name":
                config["weights"].name
        }

        for name, config
        in AI_MODEL_CONFIGS.items()
    },

    "split_image_counts": {

        str(name): int(count)

        for name, count in
        ai_split_df["split"]
        .value_counts()
        .items()
    },

    "checkpoint_files": checkpoint_records
}

config_path = (
    AI_CHECKPOINT_DIR
    / "experiment_config.json"
)

with open(
    config_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        ai_experiment_config,
        file,
        indent=2,
        ensure_ascii=False
    )

# ------------------------------------------------------------
# 5. VERIFY SAVED CONFIGURATION
# ------------------------------------------------------------

with open(
    config_path,
    "r",
    encoding="utf-8"
) as file:

    restored_config = json.load(file)

assert restored_config == ai_experiment_config

for record in restored_config["checkpoint_files"]:

    path = AI_CHECKPOINT_DIR / record["file"]

    assert path.is_file()

    current_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    assert current_hash == record["sha256"]

# ------------------------------------------------------------
# 6. IMAGE PATH ACCESSIBILITY
# ------------------------------------------------------------

missing_image_paths = [

    str(path)

    for path in ai_split_df["image_path"]

    if not Path(path).is_file()
]

assert len(missing_image_paths) == 0, (
    f"Missing images: {len(missing_image_paths)}"
)

# ------------------------------------------------------------
# 7. FINAL SUMMARY
# ------------------------------------------------------------

ai_checkpoint_summary_df = pd.DataFrame(
    checkpoint_records
)

display(
    ai_checkpoint_summary_df.drop(
        columns="sha256"
    ).round(4)
)

print("=" * 65)
print("AI EVALUATION CHECKPOINT VALIDATION")
print("=" * 65)

print("Checkpoint directory:", AI_CHECKPOINT_DIR)

print("Saved data files:", len(checkpoint_records))

print("Experiment configuration: PASSED")

print("Data integrity validation: PASSED")

print("Source-level split validation: PASSED")

print("Category mapping validation: PASSED")

print("Accessible images:", len(ai_split_df))

print("Missing images:", len(missing_image_paths))

print("Models preserved:", len(AI_MODEL_CONFIGS))

print("Images reprocessed: 0")

print("Model inference performed: 0")

print(
    "Total checkpoint size (MB):",
    round(
        ai_checkpoint_summary_df["size_mb"].sum(),
        3
    )
)

print(
    "Elapsed seconds:",
    round(
        time.perf_counter() - checkpoint_start,
        3
    )
)

print("\nAI CHECKPOINT READY FOR GPU TRANSITION")

# %% Original notebook cell 296
# ============================================================
# GPU ENVIRONMENT AND AI CHECKPOINT RESTORATION
# ============================================================

import os
import json
import hashlib
import time
import random

import numpy as np
import pandas as pd
import torch
import torchvision

from pathlib import Path
from torchvision import models
from IPython.display import display

restore_start = time.perf_counter()

# ------------------------------------------------------------
# 1. PROJECT DIRECTORY
# ------------------------------------------------------------

assert PROJECT_DIR.is_dir(), "Önce proje kurulum hücresini çalıştırın."

PROJECT_DIR = Path(
    str(__import__("os").environ.get("VISUALLIMIT_PROJECT_DIR", "/content/drive/MyDrive/VisualLimit"))
)

AI_DIR = PROJECT_DIR / "ai_evaluation"

AI_CHECKPOINT_DIR = AI_DIR / "checkpoints"
AI_PREDICTION_DIR = AI_DIR / "predictions"
AI_TABLE_DIR = AI_DIR / "tables"
AI_FIGURE_DIR = AI_DIR / "figures"
AI_METADATA_DIR = AI_DIR / "metadata"

for directory in [
    AI_CHECKPOINT_DIR,
    AI_PREDICTION_DIR,
    AI_TABLE_DIR,
    AI_FIGURE_DIR,
    AI_METADATA_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

# ------------------------------------------------------------
# 2. GPU VALIDATION
# ------------------------------------------------------------

print("PyTorch version:", torch.__version__)
print("Torchvision version:", torchvision.__version__)

assert torch.cuda.is_available(), (
    "CUDA is unavailable. Select a GPU runtime."
)

AI_DEVICE = torch.device("cuda:0")

gpu_properties = (
    torch.cuda.get_device_properties(0)
)

print("\nGPU:", torch.cuda.get_device_name(0))

print(
    "GPU memory (GB):",
    round(
        gpu_properties.total_memory / 1024**3,
        2
    )
)

print("CUDA version:", torch.version.cuda)

# ------------------------------------------------------------
# 3. LOAD EXPERIMENT CONFIGURATION
# ------------------------------------------------------------

config_path = (
    AI_CHECKPOINT_DIR
    / "experiment_config.json"
)

assert config_path.is_file()

with open(
    config_path,
    "r",
    encoding="utf-8"
) as file:

    ai_experiment_config = json.load(file)

assert (
    ai_experiment_config["checkpoint_version"]
    == "1.0"
)

AI_SEED = int(
    ai_experiment_config["inference_seed"]
)

SPLIT_SEED = int(
    ai_experiment_config["split_seed"]
)

AI_OPTIMIZATION_SEEDS = (
    ai_experiment_config["optimization_seeds"]
)

IP_KEYS = (
    ai_experiment_config["identity_columns"]
)

REPO_DIR = Path(
    ai_experiment_config["repository_directory"]
)

repo_commit = (
    ai_experiment_config["repository_commit"]
)

# ------------------------------------------------------------
# 4. REPRODUCIBILITY SETTINGS
# ------------------------------------------------------------

random.seed(AI_SEED)

np.random.seed(AI_SEED)

torch.manual_seed(AI_SEED)

torch.cuda.manual_seed_all(AI_SEED)

torch.backends.cudnn.benchmark = False

torch.backends.cudnn.deterministic = True

torch.backends.cuda.matmul.allow_tf32 = False

torch.backends.cudnn.allow_tf32 = False

# ------------------------------------------------------------
# 5. CHECKPOINT INTEGRITY VERIFICATION
# ------------------------------------------------------------

restore_records = []

for record in ai_experiment_config[
    "checkpoint_files"
]:

    path = AI_CHECKPOINT_DIR / record["file"]

    assert path.is_file(), (
        f"Missing checkpoint: {path.name}"
    )

    current_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    assert current_hash == record["sha256"], (
        f"Checkpoint integrity error: {path.name}"
    )

    restore_records.append({

        "file": path.name,

        "size_mb": (
            path.stat().st_size / 1024**2
        ),

        "integrity": "PASSED"
    })

# ------------------------------------------------------------
# 6. RESTORE EXPERIMENT TABLES
# ------------------------------------------------------------

ai_benchmark_df = pd.read_parquet(
    AI_CHECKPOINT_DIR / "ai_benchmark.parquet"
)

ai_split_df = pd.read_parquet(
    AI_CHECKPOINT_DIR / "ai_split.parquet"
)

source_assignment_df = pd.read_parquet(
    AI_CHECKPOINT_DIR / "source_assignment.parquet"
)

ai_model_metadata_df = pd.read_parquet(
    AI_CHECKPOINT_DIR / "model_metadata.parquet"
)

ai_mapping_df = pd.read_parquet(
    AI_CHECKPOINT_DIR / "category_mapping.parquet"
)

mapping_test_df = pd.read_parquet(
    AI_CHECKPOINT_DIR / "mapping_tests.parquet"
)

# ------------------------------------------------------------
# 7. RESTORE CATEGORY MAPPING
# ------------------------------------------------------------

AI_CATEGORY_ORDER = (
    ai_experiment_config["category_order"]
)

AI_CATEGORIES = list(
    AI_CATEGORY_ORDER
)

AI_CATEGORY_MAPPING = (
    ai_experiment_config["category_mapping"]
)

AI_CHANCE_LEVEL = float(
    ai_experiment_config["chance_level"]
)

AI_MAPPING_MATRIX = np.load(

    AI_CHECKPOINT_DIR
    / "category_mapping_matrix.npy",

    allow_pickle=False
)

assert AI_MAPPING_MATRIX.shape == (1000, 16)

assert np.isfinite(
    AI_MAPPING_MATRIX
).all()

assert np.allclose(
    AI_MAPPING_MATRIX.sum(axis=0),
    1.0
)

assert len(AI_CATEGORY_MAPPING) == 16

assert mapping_test_df["passed"].all()

# Independently reconstruct the matrix.

reconstructed_matrix = np.zeros(
    (1000, 16),
    dtype=np.float64
)

for column, category in enumerate(
    AI_CATEGORY_ORDER
):

    indices = AI_CATEGORY_MAPPING[category]

    reconstructed_matrix[
        indices,
        column
    ] = 1.0 / len(indices)

np.testing.assert_array_equal(
    AI_MAPPING_MATRIX,
    reconstructed_matrix
)

# ------------------------------------------------------------
# 8. RESTORE MODEL CONFIGURATIONS
# ------------------------------------------------------------

AI_MODEL_CONFIGS = {}

for model_name, config in (
    ai_experiment_config["models"].items()
):

    builder = getattr(
        models,
        config["builder"]
    )

    weights_enum = getattr(
        models,
        config["weights_enum"]
    )

    weights = getattr(
        weights_enum,
        config["weights_name"]
    )

    AI_MODEL_CONFIGS[model_name] = {

        "architecture":
            config["architecture"],

        "builder":
            builder,

        "weights":
            weights
    }

assert len(AI_MODEL_CONFIGS) == 5

reference_labels = list(
    AI_MODEL_CONFIGS["resnet50"][
        "weights"
    ].meta["categories"]
)

for model_name, config in (
    AI_MODEL_CONFIGS.items()
):

    assert list(
        config["weights"].meta["categories"]
    ) == reference_labels

# Verify mapped labels against the saved CPU session.

for row in ai_mapping_df.itertuples(
    index=False
):

    assert (
        reference_labels[row.imagenet_index]
        == row.torchvision_label
    )

# ------------------------------------------------------------
# 9. RESTORE CATEGORY DECISION FUNCTIONS
# ------------------------------------------------------------

def original_category_scores(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    return np.stack(

        [
            probabilities[
                ...,
                AI_CATEGORY_MAPPING[category]
            ].mean(axis=-1)

            for category in AI_CATEGORY_ORDER
        ],

        axis=-1
    )


def original_category_ranking(probabilities):

    scores = original_category_scores(
        probabilities
    )

    sorted_indices = np.flip(

        np.argsort(
            scores,
            axis=-1
        ),

        axis=-1
    )

    return np.take(
        np.asarray(AI_CATEGORY_ORDER),
        sorted_indices
    )


def aggregate_imagenet_probabilities(
    probabilities
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    if probabilities.ndim not in (1, 2):

        raise ValueError(
            "Invalid probability dimensions."
        )

    if probabilities.shape[-1] != 1000:

        raise ValueError(
            "Expected 1000 ImageNet classes."
        )

    if not np.isfinite(
        probabilities
    ).all():

        raise ValueError(
            "Non-finite probabilities."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise ValueError(
            "Invalid probability range."
        )

    if not np.allclose(

        probabilities.sum(axis=-1),

        1.0,

        atol=1e-6,

        rtol=1e-6
    ):

        raise ValueError(
            "Probabilities must sum to one."
        )

    return probabilities @ AI_MAPPING_MATRIX


def predict_human_categories(probabilities):

    scores = aggregate_imagenet_probabilities(
        probabilities
    )

    ranking = original_category_ranking(
        probabilities
    )

    return ranking[..., 0], scores


def logits_to_human_categories(logits):

    assert isinstance(
        logits,
        torch.Tensor
    )

    assert logits.ndim == 2

    assert logits.shape[1] == 1000

    probabilities = torch.softmax(

        logits.float(),

        dim=1

    ).detach().cpu().numpy()

    return predict_human_categories(
        probabilities
    )

# ------------------------------------------------------------
# 10. RESTORED DATA VALIDATION
# ------------------------------------------------------------

assert len(ai_benchmark_df) == 7360

assert len(ai_split_df) == 7360

assert not ai_split_df.duplicated(
    IP_KEYS
).any()

assert ai_split_df["human_trials"].sum() == 29440

assert (
    ai_split_df["correct_responses"].sum()
    == 17069
)

assert (
    ai_split_df.groupby("source_id")["split"]
    .nunique()
    .eq(1)
    .all()
)

assert (
    ai_split_df["split"]
    .value_counts()
    .to_dict()
    == ai_experiment_config["split_image_counts"]
)

# Verify identity and benchmark data.

pd.testing.assert_frame_equal(

    ai_benchmark_df
    .sort_values(IP_KEYS)
    .reset_index(drop=True),

    ai_split_df
    .drop(columns="split")
    .sort_values(IP_KEYS)
    .reset_index(drop=True),

    check_exact=True
)

# ------------------------------------------------------------
# 11. IMAGE ACCESSIBILITY
# ------------------------------------------------------------

missing_image_paths = [

    str(path)

    for path in ai_split_df["image_path"]

    if not Path(path).is_file()
]

assert not missing_image_paths, (
    f"Missing images: {len(missing_image_paths)}"
)

# ------------------------------------------------------------
# 12. GPU SMOKE TEST
# ------------------------------------------------------------

gpu_test_logits = torch.randn(

    16,
    1000,

    device=AI_DEVICE
)

gpu_test_predictions, gpu_test_scores = (
    logits_to_human_categories(
        gpu_test_logits
    )
)

assert gpu_test_scores.shape == (16, 16)

assert np.isfinite(
    gpu_test_scores
).all()

assert set(
    gpu_test_predictions
).issubset(
    AI_CATEGORY_ORDER
)

torch.cuda.synchronize()

del gpu_test_logits

torch.cuda.empty_cache()

# ------------------------------------------------------------
# 13. SAVE GPU ENVIRONMENT METADATA
# ------------------------------------------------------------

gpu_environment_metadata = {

    "device": str(AI_DEVICE),

    "gpu_name":
        torch.cuda.get_device_name(0),

    "gpu_memory_bytes":
        int(gpu_properties.total_memory),

    "pytorch_version":
        str(torch.__version__),

    "torchvision_version":
        str(torchvision.__version__),

    "cuda_version":
        torch.version.cuda,

    "seed": AI_SEED,

    "cudnn_deterministic": True,

    "cudnn_benchmark": False,

    "tf32_enabled": False,

    "model_count": len(AI_MODEL_CONFIGS)
}

with open(

    AI_METADATA_DIR / "gpu_environment.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        gpu_environment_metadata,
        file,
        indent=2
    )

# ------------------------------------------------------------
# 14. FINAL SUMMARY
# ------------------------------------------------------------

display(
    pd.DataFrame(
        restore_records
    ).round(4)
)

display(
    ai_model_metadata_df
)

print("\n" + "=" * 65)
print("GPU ENVIRONMENT RESTORATION")
print("=" * 65)

print("Device:", AI_DEVICE)

print("GPU:", torch.cuda.get_device_name(0))

print("Checkpoint integrity: PASSED")

print("Benchmark restoration: PASSED")

print("Source split restoration: PASSED")

print("Category mapping restoration: PASSED")

print("Model class order consistency: PASSED")

print("GPU smoke test: PASSED")

print("Accessible images:", len(ai_split_df))

print("Missing images:", len(missing_image_paths))

print("Restored models:", len(AI_MODEL_CONFIGS))

print("Images reprocessed: 0")

print("Model weights downloaded: 0")

print("Model inference performed: 0")

print(

    "Elapsed seconds:",

    round(
        time.perf_counter() - restore_start,
        3
    )
)

print("\nGPU ENVIRONMENT READY FOR MODEL INFERENCE")

# %% Original notebook cell 298
# ============================================================
# FIVE-MODEL PILOT INFERENCE EXPERIMENT
# ============================================================

import gc
import time
import json

from PIL import Image
from tqdm.auto import tqdm

pilot_start = time.perf_counter()

# ------------------------------------------------------------
# 1. EXPERIMENT PARAMETERS
# ------------------------------------------------------------

AI_BATCH_SIZE = 32

PILOT_IMAGES_PER_DATASET = 32

AI_MODEL_CACHE_DIR = (
    AI_DIR / "model_weights"
)

AI_MODEL_CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Preserve downloaded weights across Colab sessions.

torch.hub.set_dir(
    str(AI_MODEL_CACHE_DIR)
)

assert torch.cuda.is_available()

assert len(AI_MODEL_CONFIGS) == 5

assert len(AI_CATEGORY_ORDER) == 16

# ------------------------------------------------------------
# 2. SELECT PILOT IMAGES FROM TRAIN SPLIT
# ------------------------------------------------------------

pilot_train_df = ai_split_df.loc[
    ai_split_df["split"].eq("train")
].copy()

pilot_parts = []

for dataset_name, group in (
    pilot_train_df.groupby("dataset", sort=True)
):

    selected = group.sample(
        n=min(
            PILOT_IMAGES_PER_DATASET,
            len(group)
        ),
        random_state=AI_SEED
    )

    pilot_parts.append(selected)

ai_pilot_df = pd.concat(
    pilot_parts,
    ignore_index=True
)

assert len(ai_pilot_df) == 192

assert ai_pilot_df["split"].eq("train").all()

assert ai_pilot_df["dataset"].nunique() == 6

assert not ai_pilot_df.duplicated(
    IP_KEYS
).any()

print("Pilot images:", len(ai_pilot_df))

print(
    "Pilot datasets:",
    ai_pilot_df["dataset"].nunique()
)

print(
    "Initial batch size:",
    AI_BATCH_SIZE
)

display(
    ai_pilot_df.groupby("dataset")
    .size()
    .rename("pilot_images")
    .to_frame()
)

# ------------------------------------------------------------
# 3. IMAGE PREPROCESSING
# ------------------------------------------------------------

def load_ai_image(image_path, transform):

    image_path = Path(image_path)

    if not image_path.is_file():

        raise FileNotFoundError(
            image_path
        )

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        tensor = transform(image)

    assert isinstance(
        tensor,
        torch.Tensor
    )

    assert tensor.ndim == 3

    assert tensor.shape[0] == 3

    assert torch.isfinite(tensor).all()

    return tensor


def prepare_ai_batch(frame, transform):

    tensors = [

        load_ai_image(
            path,
            transform
        )

        for path in frame["image_path"]
    ]

    batch = torch.stack(
        tensors,
        dim=0
    )

    assert batch.ndim == 4

    assert batch.shape[1] == 3

    return batch

# ------------------------------------------------------------
# 4. MODEL LOADING
# ------------------------------------------------------------

def load_ai_model(model_name):

    config = AI_MODEL_CONFIGS[
        model_name
    ]

    weights = config["weights"]

    transform = weights.transforms()

    model = config["builder"](
        weights=weights
    )

    model = model.to(
        device=AI_DEVICE,
        dtype=torch.float32
    )

    model.eval()

    model.requires_grad_(False)

    assert not model.training

    assert all(
        not parameter.requires_grad
        for parameter in model.parameters()
    )

    return model, transform

# ------------------------------------------------------------
# 5. VALIDATED BATCH INFERENCE
# ------------------------------------------------------------

@torch.inference_mode()
def run_ai_batch(model, batch):

    batch = batch.to(
        device=AI_DEVICE,
        dtype=torch.float32
    )

    torch.cuda.synchronize()

    inference_start = time.perf_counter()

    logits = model(batch)

    torch.cuda.synchronize()

    inference_seconds = (
        time.perf_counter()
        - inference_start
    )

    assert isinstance(
        logits,
        torch.Tensor
    )

    assert logits.shape == (
        len(batch),
        1000
    )

    assert torch.isfinite(logits).all()

    probabilities = torch.softmax(
        logits.float(),
        dim=1
    ).cpu().numpy()

    predictions, category_scores = (
        predict_human_categories(
            probabilities
        )
    )

    assert probabilities.shape == (
        len(batch),
        1000
    )

    assert category_scores.shape == (
        len(batch),
        16
    )

    assert np.isfinite(
        category_scores
    ).all()

    assert set(predictions).issubset(
        AI_CATEGORY_ORDER
    )

    return {

        "predictions": predictions,

        "probabilities": probabilities,

        "category_scores": category_scores,

        "inference_seconds":
            inference_seconds
    }

# ------------------------------------------------------------
# 6. PILOT EXPERIMENT
# ------------------------------------------------------------

pilot_model_records = []

pilot_prediction_records = []

pilot_probability_arrays = {}

pilot_category_score_arrays = {}

for model_name in AI_MODEL_CONFIGS:

    print("\n" + "=" * 65)

    print("MODEL:", model_name)

    print("=" * 65)

    model = None

    try:

        gc.collect()

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats()

        model_start = time.perf_counter()

        # Model download and initialization.

        load_start = time.perf_counter()

        model, transform = load_ai_model(
            model_name
        )

        torch.cuda.synchronize()

        model_load_seconds = (
            time.perf_counter()
            - load_start
        )

        parameter_count = sum(
            parameter.numel()
            for parameter in model.parameters()
        )

        expected_parameters = int(

            ai_model_metadata_df.loc[
                ai_model_metadata_df["model"].eq(
                    model_name
                ),
                "parameters"
            ].iloc[0]
        )

        assert (
            parameter_count
            == expected_parameters
        )

        # ----------------------------------------------------
        # GPU warm-up (excluded from measured inference)
        # ----------------------------------------------------

        warmup_batch = prepare_ai_batch(
            ai_pilot_df.iloc[:AI_BATCH_SIZE],
            transform
        )

        warmup_result = run_ai_batch(
            model,
            warmup_batch
        )

        del warmup_batch
        del warmup_result

        # ----------------------------------------------------
        # Timed pilot batches
        # ----------------------------------------------------

        model_predictions = []

        model_probabilities = []

        model_category_scores = []

        total_inference_seconds = 0.0

        total_preprocessing_seconds = 0.0

        batch_times = []

        for start_index in tqdm(

            range(
                0,
                len(ai_pilot_df),
                AI_BATCH_SIZE
            ),

            desc=f"Pilot: {model_name}"
        ):

            batch_frame = ai_pilot_df.iloc[

                start_index:

                start_index + AI_BATCH_SIZE
            ]

            preprocessing_start = (
                time.perf_counter()
            )

            batch = prepare_ai_batch(
                batch_frame,
                transform
            )

            total_preprocessing_seconds += (

                time.perf_counter()
                - preprocessing_start
            )

            result = run_ai_batch(
                model,
                batch
            )

            batch_seconds = result[
                "inference_seconds"
            ]

            total_inference_seconds += (
                batch_seconds
            )

            batch_times.append(
                batch_seconds
            )

            model_predictions.extend(
                result["predictions"].tolist()
            )

            model_probabilities.append(
                result["probabilities"]
            )

            model_category_scores.append(
                result["category_scores"]
            )

            del batch
            del result

        # ----------------------------------------------------
        # Validate complete pilot predictions
        # ----------------------------------------------------

        model_predictions = np.asarray(
            model_predictions
        )

        model_probabilities = np.concatenate(
            model_probabilities,
            axis=0
        )

        model_category_scores = np.concatenate(
            model_category_scores,
            axis=0
        )

        assert len(model_predictions) == 192

        assert model_probabilities.shape == (
            192,
            1000
        )

        assert model_category_scores.shape == (
            192,
            16
        )

        assert np.allclose(

            model_probabilities.sum(axis=1),

            1.0,

            atol=1e-6
        )

        true_categories = (
            ai_pilot_df["category"].to_numpy()
        )

        correct_predictions = (
            model_predictions
            == true_categories
        )

        pilot_accuracy = float(
            correct_predictions.mean()
        )

        peak_allocated_gb = (

            torch.cuda.max_memory_allocated()

            / 1024**3
        )

        peak_reserved_gb = (

            torch.cuda.max_memory_reserved()

            / 1024**3
        )

        model_total_seconds = (
            time.perf_counter()
            - model_start
        )

        # ----------------------------------------------------
        # Preserve pilot predictions
        # ----------------------------------------------------

        for position, row in enumerate(

            ai_pilot_df.to_dict("records")
        ):

            record = {

                key: row[key]

                for key in IP_KEYS
            }

            record.update({

                "model": model_name,

                "split": row["split"],

                "image_path": row["image_path"],

                "true_category": row["category"],

                "predicted_category":
                    model_predictions[position],

                "correct": int(
                    correct_predictions[position]
                )
            })

            pilot_prediction_records.append(
                record
            )

        pilot_probability_arrays[
            model_name
        ] = model_probabilities

        pilot_category_score_arrays[
            model_name
        ] = model_category_scores

        pilot_model_records.append({

            "model": model_name,

            "architecture":
                AI_MODEL_CONFIGS[model_name][
                    "architecture"
                ],

            "parameters": parameter_count,

            "pilot_images": len(ai_pilot_df),

            "batch_size": AI_BATCH_SIZE,

            "accuracy_pct":
                pilot_accuracy * 100,

            "model_load_seconds":
                model_load_seconds,

            "preprocessing_seconds":
                total_preprocessing_seconds,

            "inference_seconds":
                total_inference_seconds,

            "mean_batch_seconds":
                float(np.mean(batch_times)),

            "inference_ms_per_image":

                total_inference_seconds
                / len(ai_pilot_df)
                * 1000,

            "inference_images_per_second":

                len(ai_pilot_df)
                / total_inference_seconds,

            "peak_allocated_gpu_gb":
                peak_allocated_gb,

            "peak_reserved_gpu_gb":
                peak_reserved_gb,

            "total_seconds":
                model_total_seconds,

            "status": "PASSED"
        })

        print(
            "Pilot accuracy:",
            round(pilot_accuracy * 100, 2),
            "%"
        )

        print(
            "Peak allocated GPU memory:",
            round(peak_allocated_gb, 3),
            "GB"
        )

        print(
            "Inference seconds:",
            round(total_inference_seconds, 3)
        )

        print("Model validation: PASSED")

    finally:

        if model is not None:

            del model

        gc.collect()

        torch.cuda.empty_cache()

# ------------------------------------------------------------
# 7. FINAL PILOT VALIDATION
# ------------------------------------------------------------

ai_pilot_summary_df = pd.DataFrame(
    pilot_model_records
)

ai_pilot_predictions_df = pd.DataFrame(
    pilot_prediction_records
)

assert len(ai_pilot_summary_df) == 5

assert len(ai_pilot_predictions_df) == 960

assert ai_pilot_summary_df[
    "status"
].eq("PASSED").all()

assert not ai_pilot_predictions_df.duplicated(
    IP_KEYS + ["model"]
).any()

assert (

    ai_pilot_predictions_df
    .groupby("model")
    .size()
    .eq(192)
    .all()
)

assert ai_pilot_predictions_df[
    "split"
].eq("train").all()

# ------------------------------------------------------------
# 8. ESTIMATE FULL BENCHMARK DURATION
# ------------------------------------------------------------

ai_pilot_summary_df[
    "estimated_full_inference_minutes"
] = (

    ai_pilot_summary_df["inference_seconds"]

    / ai_pilot_summary_df["pilot_images"]

    * len(ai_split_df)

    / 60
)

ai_pilot_summary_df[
    "estimated_full_preprocess_minutes"
] = (

    ai_pilot_summary_df["preprocessing_seconds"]

    / ai_pilot_summary_df["pilot_images"]

    * len(ai_split_df)

    / 60
)

ai_pilot_summary_df[
    "estimated_full_compute_minutes"
] = (

    ai_pilot_summary_df[
        "estimated_full_inference_minutes"
    ]

    +

    ai_pilot_summary_df[
        "estimated_full_preprocess_minutes"
    ]
)

# ------------------------------------------------------------
# 9. SAVE PILOT RESULTS
# ------------------------------------------------------------

AI_PILOT_DIR = AI_DIR / "pilot"

AI_PILOT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

ai_pilot_df.to_parquet(

    AI_PILOT_DIR / "pilot_image_manifest.parquet",

    index=False
)

ai_pilot_summary_df.to_csv(

    AI_PILOT_DIR / "pilot_summary.csv",

    index=False
)

ai_pilot_predictions_df.to_parquet(

    AI_PILOT_DIR / "pilot_predictions.parquet",

    index=False
)

for model_name in AI_MODEL_CONFIGS:

    np.savez_compressed(

        AI_PILOT_DIR / f"{model_name}_outputs.npz",

        probabilities=pilot_probability_arrays[
            model_name
        ],

        category_scores=pilot_category_score_arrays[
            model_name
        ]
    )

# ------------------------------------------------------------
# 10. FINAL SUMMARY
# ------------------------------------------------------------

display(

    ai_pilot_summary_df[[

        "model",

        "pilot_images",

        "batch_size",

        "accuracy_pct",

        "inference_ms_per_image",

        "inference_images_per_second",

        "peak_allocated_gpu_gb",

        "peak_reserved_gpu_gb",

        "estimated_full_compute_minutes",

        "status"

    ]].round(4)
)

print("\n" + "=" * 65)

print("FIVE-MODEL PILOT EXPERIMENT SUMMARY")

print("=" * 65)

print("GPU:", torch.cuda.get_device_name(0))

print("Models evaluated:", len(ai_pilot_summary_df))

print("Images per model:", len(ai_pilot_df))

print(
    "Total pilot predictions:",
    len(ai_pilot_predictions_df)
)

print("Output validation: PASSED")

print("Category mapping validation: PASSED")

print("Test split used: NO")

print("Batch size:", AI_BATCH_SIZE)

print("Precision: FP32")

print(

    "Estimated full benchmark compute (minutes):",

    round(

        ai_pilot_summary_df[
            "estimated_full_compute_minutes"
        ].sum(),

        2
    )
)

print(

    "Total pilot elapsed seconds:",

    round(
        time.perf_counter() - pilot_start,
        2
    )
)

print("Results saved to:", AI_PILOT_DIR)

print("\nFIVE-MODEL PILOT COMPLETED")

# %% Original notebook cell 300
# ============================================================
# LOCAL IMAGE CACHE OPTIMIZATION
# ============================================================

import shutil
import hashlib
import time

from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm

local_cache_start = time.perf_counter()

AI_LOCAL_IMAGE_DIR = Path(
    "/content/visuallimit_image_cache"
)

AI_LOCAL_IMAGE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

AI_CACHE_WORKERS = 8

# ------------------------------------------------------------
# 1. PREPARE IMAGE MANIFEST
# ------------------------------------------------------------

ai_inference_df = (
    ai_split_df
    .sort_values(IP_KEYS)
    .reset_index(drop=True)
    .copy()
)

assert len(ai_inference_df) == 7360

assert not ai_inference_df.duplicated(
    IP_KEYS
).any()

assert ai_inference_df[
    "image_path"
].nunique() == 7360

source_paths = [
    Path(path)
    for path in ai_inference_df["image_path"]
]

total_source_bytes = sum(
    path.stat().st_size
    for path in source_paths
)

free_disk_bytes = shutil.disk_usage(
    AI_LOCAL_IMAGE_DIR
).free

print(
    "Source images (GB):",
    round(total_source_bytes / 1024**3, 3)
)

print(
    "Available local disk (GB):",
    round(free_disk_bytes / 1024**3, 3)
)

assert free_disk_bytes > total_source_bytes * 1.2

# ------------------------------------------------------------
# 2. VERIFIED LOCAL COPY
# ------------------------------------------------------------

def cache_ai_image(source_path):

    source_path = Path(source_path)

    path_hash = hashlib.sha256(
        str(source_path).encode("utf-8")
    ).hexdigest()

    local_path = (
        AI_LOCAL_IMAGE_DIR
        / f"{path_hash}{source_path.suffix.lower()}"
    )

    source_bytes = source_path.read_bytes()

    source_hash = hashlib.sha256(
        source_bytes
    ).hexdigest()

    cache_hit = False

    if local_path.is_file():

        local_hash = hashlib.sha256(
            local_path.read_bytes()
        ).hexdigest()

        cache_hit = (
            local_hash == source_hash
        )

    if not cache_hit:

        temporary_path = local_path.with_suffix(
            local_path.suffix + ".tmp"
        )

        temporary_path.write_bytes(
            source_bytes
        )

        temporary_path.replace(
            local_path
        )

    local_hash = hashlib.sha256(
        local_path.read_bytes()
    ).hexdigest()

    assert source_hash == local_hash

    return {

        "image_path": str(source_path),

        "local_image_path": str(local_path),

        "image_sha256": source_hash,

        "image_bytes": len(source_bytes),

        "cache_hit": cache_hit,

        "integrity": "PASSED"
    }

# ------------------------------------------------------------
# 3. PARALLEL IMAGE CACHING
# ------------------------------------------------------------

with ThreadPoolExecutor(
    max_workers=AI_CACHE_WORKERS
) as executor:

    cache_records = list(

        tqdm(

            executor.map(
                cache_ai_image,
                source_paths
            ),

            total=len(source_paths),

            desc="Preparing verified local images"
        )
    )

ai_local_cache_df = pd.DataFrame(
    cache_records
)

assert len(ai_local_cache_df) == 7360

assert ai_local_cache_df[
    "integrity"
].eq("PASSED").all()

assert ai_local_cache_df[
    "local_image_path"
].nunique() == 7360

# ------------------------------------------------------------
# 4. MERGE LOCAL PATHS
# ------------------------------------------------------------

ai_inference_df = ai_inference_df.merge(

    ai_local_cache_df[[

        "image_path",

        "local_image_path",

        "image_sha256"

    ]],

    on="image_path",

    how="left",

    validate="one_to_one"
)

assert len(ai_inference_df) == 7360

assert ai_inference_df[
    "local_image_path"
].notna().all()

assert all(

    Path(path).is_file()

    for path in
    ai_inference_df["local_image_path"]
)

assert ai_inference_df[
    "human_trials"
].sum() == 29440

assert ai_inference_df[
    "correct_responses"
].sum() == 17069

# Verify that original experiment data is unchanged.

pd.testing.assert_frame_equal(

    ai_split_df
    .sort_values(IP_KEYS)
    .reset_index(drop=True),

    ai_inference_df
    .drop(columns=[
        "local_image_path",
        "image_sha256"
    ])
    .sort_values(IP_KEYS)
    .reset_index(drop=True),

    check_exact=True
)

# ------------------------------------------------------------
# 5. UPDATE BATCH PREPARATION
# ------------------------------------------------------------

def prepare_ai_batch(frame, transform):

    path_column = (

        "local_image_path"

        if "local_image_path" in frame.columns

        else "image_path"
    )

    tensors = [

        load_ai_image(
            path,
            transform
        )

        for path in frame[path_column]
    ]

    batch = torch.stack(
        tensors,
        dim=0
    )

    assert batch.ndim == 4

    assert batch.shape[1] == 3

    return batch

# ------------------------------------------------------------
# 6. VALIDATE PREPROCESSING EQUIVALENCE
# ------------------------------------------------------------

preprocessing_test_df = (

    ai_inference_df.loc[
        ai_inference_df["split"].eq("train")
    ]

    .groupby("dataset", group_keys=False)

    .sample(
        n=2,
        random_state=AI_SEED
    )
)

preprocessing_test_records = []

for model_name, config in AI_MODEL_CONFIGS.items():

    transform = config["weights"].transforms()

    for row in preprocessing_test_df.itertuples(
        index=False
    ):

        original_tensor = load_ai_image(

            row.image_path,

            transform
        )

        cached_tensor = load_ai_image(

            row.local_image_path,

            transform
        )

        identical = torch.equal(

            original_tensor,

            cached_tensor
        )

        assert identical

        preprocessing_test_records.append({

            "model": model_name,

            "dataset": row.dataset,

            "source_id": row.source_id,

            "identical_tensor": identical
        })

ai_cache_test_df = pd.DataFrame(
    preprocessing_test_records
)

assert len(ai_cache_test_df) == 60

assert ai_cache_test_df[
    "identical_tensor"
].all()

# ------------------------------------------------------------
# 7. SAVE CACHE MANIFEST AND VALIDATION
# ------------------------------------------------------------

ai_local_cache_df.to_parquet(

    AI_METADATA_DIR / "local_image_cache_manifest.parquet",

    index=False
)

ai_cache_test_df.to_csv(

    AI_METADATA_DIR / "local_cache_validation.csv",

    index=False
)

# ------------------------------------------------------------
# 8. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)

print("LOCAL IMAGE CACHE VALIDATION")

print("=" * 65)

print("Original images:", len(ai_split_df))

print("Verified local images:", len(ai_inference_df))

print(
    "Existing cache hits:",
    ai_local_cache_df["cache_hit"].sum()
)

print(
    "New local copies:",
    (~ai_local_cache_df["cache_hit"]).sum()
)

print("SHA-256 integrity: PASSED")

print("Experiment identity validation: PASSED")

print(
    "Preprocessing equivalence tests:",
    ai_cache_test_df["identical_tensor"].sum(),
    "/",
    len(ai_cache_test_df)
)

print("Image contents modified: 0")

print("Feature extraction repeated: 0")

print(
    "Local cache size (GB):",
    round(
        ai_local_cache_df["image_bytes"].sum()
        / 1024**3,
        3
    )
)

print(
    "Elapsed seconds:",
    round(
        time.perf_counter() - local_cache_start,
        2
    )
)

print("\nLOCAL IMAGE CACHE READY")

# %% Original notebook cell 302
# ============================================================
# FULL FIVE-MODEL BENCHMARK WITH RESUMABLE CHECKPOINTS
# ============================================================

import gc
import json
import hashlib
import time

import numpy as np
import pandas as pd
import torch

from tqdm.auto import tqdm
from pathlib import Path

benchmark_start = time.perf_counter()

# ------------------------------------------------------------
# 1. EXPERIMENT CONFIGURATION
# ------------------------------------------------------------

AI_BATCH_SIZE = 32

AI_CHECKPOINT_BATCHES = 10

AI_CHUNK_SIZE = (
    AI_BATCH_SIZE * AI_CHECKPOINT_BATCHES
)

AI_FULL_CHECKPOINT_DIR = (
    AI_DIR / "inference_checkpoints"
)

AI_FULL_CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

assert torch.cuda.is_available()

assert len(AI_MODEL_CONFIGS) == 5

assert len(ai_inference_df) == 7360

assert not ai_inference_df.duplicated(
    IP_KEYS
).any()

assert ai_inference_df[
    "local_image_path"
].notna().all()

assert all(
    Path(path).is_file()
    for path in ai_inference_df["local_image_path"]
)

ai_inference_df = (
    ai_inference_df
    .sort_values(IP_KEYS)
    .reset_index(drop=True)
)

AI_TOTAL_IMAGES = len(ai_inference_df)

AI_TOTAL_CHUNKS = (
    AI_TOTAL_IMAGES + AI_CHUNK_SIZE - 1
) // AI_CHUNK_SIZE

AI_SCORE_COLUMNS = [
    f"score_{category}"
    for category in AI_CATEGORY_ORDER
]

AI_MAPPED_INDICES = sorted({
    index
    for indices in AI_CATEGORY_MAPPING.values()
    for index in indices
})

print("Models:", len(AI_MODEL_CONFIGS))
print("Images per model:", AI_TOTAL_IMAGES)
print("Batch size:", AI_BATCH_SIZE)
print("Images per checkpoint:", AI_CHUNK_SIZE)
print("Checkpoints per model:", AI_TOTAL_CHUNKS)
print("Precision: FP32")

# ------------------------------------------------------------
# 2. EXPERIMENT SIGNATURE
# ------------------------------------------------------------

def hash_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def hash_json(data):

    return hashlib.sha256(

        json.dumps(
            data,
            sort_keys=True,
            ensure_ascii=False
        ).encode("utf-8")

    ).hexdigest()


identity_columns = IP_KEYS + [
    "image_sha256",
    "split"
]

benchmark_identity_hash = hash_json(

    ai_inference_df[
        identity_columns
    ].to_dict("records")
)

mapping_matrix_hash = hashlib.sha256(

    AI_MAPPING_MATRIX.tobytes()

).hexdigest()


def create_model_signature(model_name):

    config = AI_MODEL_CONFIGS[model_name]

    signature_data = {

        "version": "1.0",

        "model": model_name,

        "weights": str(config["weights"]),

        "weights_url": config["weights"].url,

        "transform": repr(
            config["weights"].transforms()
        ),

        "benchmark_identity":
            benchmark_identity_hash,

        "mapping_matrix":
            mapping_matrix_hash,

        "category_order":
            AI_CATEGORY_ORDER,

        "batch_size":
            AI_BATCH_SIZE,

        "chunk_size":
            AI_CHUNK_SIZE,

        "precision": "float32",

        "pytorch": str(torch.__version__),

        "torchvision":
            str(torchvision.__version__),

        "cuda": torch.version.cuda,

        "gpu": torch.cuda.get_device_name(0),

        "deterministic":
            torch.backends.cudnn.deterministic,

        "tf32":
            torch.backends.cuda.matmul.allow_tf32
    }

    return hash_json(signature_data)


# ------------------------------------------------------------
# 3. CHECKPOINT PATHS
# ------------------------------------------------------------

def get_chunk_paths(model_name, chunk_index):

    directory = (
        AI_FULL_CHECKPOINT_DIR / model_name
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    prefix = f"chunk_{chunk_index:03d}"

    return {

        "table":
            directory / f"{prefix}.parquet",

        "arrays":
            directory / f"{prefix}.npz",

        "manifest":
            directory / f"{prefix}.json"
    }


# ------------------------------------------------------------
# 4. VALIDATE PREDICTION OUTPUTS
# ------------------------------------------------------------

def validate_prediction_chunk(
    predictions_df,
    probabilities,
    category_scores,
    expected_frame,
    model_name
):

    n = len(expected_frame)

    assert len(predictions_df) == n

    assert probabilities.shape == (
        n, 1000
    )

    assert category_scores.shape == (
        n, 16
    )

    assert np.isfinite(
        probabilities
    ).all()

    assert np.isfinite(
        category_scores
    ).all()

    assert (
        (probabilities >= 0).all()
        and (probabilities <= 1).all()
    )

    assert np.allclose(

        probabilities.sum(axis=1),

        1.0,

        atol=1e-6,

        rtol=1e-6
    )

    assert predictions_df[
        "model"
    ].eq(model_name).all()

    assert not predictions_df.duplicated(
        IP_KEYS
    ).any()

    pd.testing.assert_frame_equal(

        predictions_df[
            identity_columns
        ].reset_index(drop=True),

        expected_frame[
            identity_columns
        ].reset_index(drop=True),

        check_dtype=False
    )

    assert np.array_equal(

        predictions_df[
            "true_category"
        ].to_numpy(),

        expected_frame[
            "category"
        ].to_numpy()
    )

    expected_predictions, expected_scores = (
        predict_human_categories(
            probabilities
        )
    )

    assert np.array_equal(

        predictions_df[
            "predicted_category"
        ].to_numpy(),

        expected_predictions
    )

    np.testing.assert_allclose(

        category_scores,

        expected_scores,

        rtol=1e-7,

        atol=1e-12
    )

    expected_correct = (

        predictions_df[
            "predicted_category"
        ].to_numpy()

        ==

        predictions_df[
            "true_category"
        ].to_numpy()

    ).astype(int)

    assert np.array_equal(

        predictions_df["correct"].to_numpy(),

        expected_correct
    )

    np.testing.assert_allclose(

        predictions_df[
            AI_SCORE_COLUMNS
        ].to_numpy(),

        category_scores,

        rtol=1e-7,

        atol=1e-12
    )

    return True


# ------------------------------------------------------------
# 5. SAVE VERIFIED CHECKPOINT
# ------------------------------------------------------------

def save_inference_chunk(
    model_name,
    chunk_index,
    predictions_df,
    probabilities,
    category_scores,
    expected_frame,
    signature,
    timing
):

    validate_prediction_chunk(

        predictions_df,

        probabilities,

        category_scores,

        expected_frame,

        model_name
    )

    paths = get_chunk_paths(
        model_name,
        chunk_index
    )

    temporary_table = paths[
        "table"
    ].with_suffix(".tmp.parquet")

    temporary_arrays = paths[
        "arrays"
    ].with_suffix(".tmp.npz")

    temporary_manifest = paths[
        "manifest"
    ].with_suffix(".tmp.json")

    predictions_df.to_parquet(

        temporary_table,

        index=False,

        compression="snappy"
    )

    np.savez_compressed(

        temporary_arrays,

        probabilities=probabilities,

        category_scores=category_scores
    )

    restored_table = pd.read_parquet(
        temporary_table
    )

    with np.load(

        temporary_arrays,

        allow_pickle=False

    ) as arrays:

        restored_probabilities = arrays[
            "probabilities"
        ]

        restored_scores = arrays[
            "category_scores"
        ]

    pd.testing.assert_frame_equal(

        predictions_df.reset_index(drop=True),

        restored_table.reset_index(drop=True),

        check_exact=True
    )

    np.testing.assert_array_equal(

        probabilities,

        restored_probabilities
    )

    np.testing.assert_array_equal(

        category_scores,

        restored_scores
    )

    manifest = {

        "model": model_name,

        "chunk_index": chunk_index,

        "signature": signature,

        "images": len(predictions_df),

        "table_sha256":
            hash_file(temporary_table),

        "arrays_sha256":
            hash_file(temporary_arrays),

        "timing": timing
    }

    with open(

        temporary_manifest,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            manifest,
            file,
            indent=2
        )

    temporary_table.replace(
        paths["table"]
    )

    temporary_arrays.replace(
        paths["arrays"]
    )

    # Commit manifest last.

    temporary_manifest.replace(
        paths["manifest"]
    )

    return manifest


# ------------------------------------------------------------
# 6. LOAD AND VALIDATE EXISTING CHECKPOINT
# ------------------------------------------------------------

def load_inference_chunk(
    model_name,
    chunk_index,
    expected_frame,
    signature
):

    paths = get_chunk_paths(
        model_name,
        chunk_index
    )

    if not all(
        path.is_file()
        for path in paths.values()
    ):

        return None

    try:

        with open(

            paths["manifest"],

            "r",

            encoding="utf-8"

        ) as file:

            manifest = json.load(file)

        assert manifest[
            "signature"
        ] == signature

        assert manifest[
            "model"
        ] == model_name

        assert manifest[
            "chunk_index"
        ] == chunk_index

        assert manifest[
            "images"
        ] == len(expected_frame)

        assert hash_file(

            paths["table"]

        ) == manifest["table_sha256"]

        assert hash_file(

            paths["arrays"]

        ) == manifest["arrays_sha256"]

        predictions_df = pd.read_parquet(
            paths["table"]
        )

        with np.load(

            paths["arrays"],

            allow_pickle=False

        ) as arrays:

            probabilities = arrays[
                "probabilities"
            ]

            category_scores = arrays[
                "category_scores"
            ]

        validate_prediction_chunk(

            predictions_df,

            probabilities,

            category_scores,

            expected_frame,

            model_name
        )

        return {

            "predictions": predictions_df,

            "probabilities": probabilities,

            "category_scores": category_scores,

            "manifest": manifest
        }

    except Exception as error:

        print(

            f"\nInvalid checkpoint: "
            f"{model_name}/{chunk_index}: "
            f"{error}"
        )

        return None


# ------------------------------------------------------------
# 7. EXECUTE ONE CHECKPOINT CHUNK
# ------------------------------------------------------------

def evaluate_inference_chunk(
    model,
    transform,
    model_name,
    chunk_frame
):

    prediction_parts = []

    probability_parts = []

    score_parts = []

    preprocessing_seconds = 0.0

    inference_seconds = 0.0

    chunk_start = time.perf_counter()

    for start in range(

        0,

        len(chunk_frame),

        AI_BATCH_SIZE
    ):

        batch_frame = chunk_frame.iloc[

            start:

            start + AI_BATCH_SIZE
        ]

        preprocess_start = time.perf_counter()

        batch = prepare_ai_batch(

            batch_frame,

            transform
        )

        preprocessing_seconds += (

            time.perf_counter()
            - preprocess_start
        )

        result = run_ai_batch(
            model,
            batch
        )

        probabilities = result[
            "probabilities"
        ]

        category_scores = result[
            "category_scores"
        ]

        predictions = result[
            "predictions"
        ]

        batch_seconds = result[
            "inference_seconds"
        ]

        inference_seconds += batch_seconds

        batch_predictions = batch_frame[

            identity_columns + [
                "image_path",
                "human_accuracy",
                "human_trials",
                "correct_responses"
            ]

        ].copy().reset_index(drop=True)

        batch_predictions[
            "model"
        ] = model_name

        batch_predictions[
            "true_category"
        ] = batch_frame[
            "category"
        ].to_numpy()

        batch_predictions[
            "predicted_category"
        ] = predictions

        batch_predictions["correct"] = (

            predictions

            ==

            batch_predictions[
                "true_category"
            ].to_numpy()

        ).astype(np.int8)

        batch_predictions[
            "imagenet_top1_index"
        ] = probabilities.argmax(axis=1)

        batch_predictions[
            "imagenet_top1_probability"
        ] = probabilities.max(axis=1)

        batch_predictions[
            "mapped_probability_mass"
        ] = probabilities[
            :, AI_MAPPED_INDICES
        ].sum(axis=1)

        batch_predictions[
            "maximum_category_score"
        ] = category_scores.max(axis=1)

        sorted_scores = np.sort(

            category_scores,

            axis=1
        )

        batch_predictions[
            "category_score_margin"
        ] = (

            sorted_scores[:, -1]

            -

            sorted_scores[:, -2]
        )

        # Amortized forward-pass time per image.
        # Not individual image latency.

        batch_predictions[
            "inference_ms_per_image"
        ] = (

            batch_seconds

            / len(batch_frame)

            * 1000
        )

        for column_index, column in enumerate(
            AI_SCORE_COLUMNS
        ):

            batch_predictions[column] = (
                category_scores[:, column_index]
            )

        prediction_parts.append(
            batch_predictions
        )

        probability_parts.append(
            probabilities
        )

        score_parts.append(
            category_scores
        )

        del batch
        del result

    predictions_df = pd.concat(

        prediction_parts,

        ignore_index=True
    )

    probabilities = np.concatenate(

        probability_parts,

        axis=0
    )

    category_scores = np.concatenate(

        score_parts,

        axis=0
    )

    timing = {

        "preprocessing_seconds":
            preprocessing_seconds,

        "inference_seconds":
            inference_seconds,

        "chunk_compute_seconds":
            time.perf_counter() - chunk_start
    }

    validate_prediction_chunk(

        predictions_df,

        probabilities,

        category_scores,

        chunk_frame,

        model_name
    )

    return (

        predictions_df,

        probabilities,

        category_scores,

        timing
    )


# ------------------------------------------------------------
# 8. FULL BENCHMARK EXECUTION
# ------------------------------------------------------------

full_model_records = []

full_prediction_tables = []

total_new_predictions = 0

total_restored_predictions = 0

for model_name in AI_MODEL_CONFIGS:

    print("\n" + "=" * 65)

    print("FULL BENCHMARK:", model_name)

    print("=" * 65)

    model_start = time.perf_counter()

    signature = create_model_signature(
        model_name
    )

    model = None

    transform = None

    model_tables = []

    model_probability_parts = []

    model_score_parts = []

    model_timing_records = []

    cache_hits = 0

    new_chunks = 0

    try:

        gc.collect()

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats()

        progress = tqdm(

            range(AI_TOTAL_CHUNKS),

            desc=model_name,

            unit="checkpoint"
        )

        for chunk_index in progress:

            start = (
                chunk_index * AI_CHUNK_SIZE
            )

            end = min(

                start + AI_CHUNK_SIZE,

                AI_TOTAL_IMAGES
            )

            chunk_frame = (
                ai_inference_df
                .iloc[start:end]
                .reset_index(drop=True)
            )

            cached = load_inference_chunk(

                model_name,

                chunk_index,

                chunk_frame,

                signature
            )

            if cached is not None:

                predictions_df = cached[
                    "predictions"
                ]

                probabilities = cached[
                    "probabilities"
                ]

                category_scores = cached[
                    "category_scores"
                ]

                manifest = cached[
                    "manifest"
                ]

                cache_hits += 1

                total_restored_predictions += (
                    len(chunk_frame)
                )

            else:

                # Load only if an unfinished chunk exists.

                if model is None:

                    model, transform = load_ai_model(
                        model_name
                    )

                    expected_parameters = int(

                        ai_model_metadata_df.loc[

                            ai_model_metadata_df[
                                "model"
                            ].eq(model_name),

                            "parameters"

                        ].iloc[0]
                    )

                    assert sum(

                        parameter.numel()

                        for parameter
                        in model.parameters()

                    ) == expected_parameters

                    warmup_frame = (

                        ai_inference_df.loc[

                            ai_inference_df[
                                "split"
                            ].eq("train")

                        ].iloc[:AI_BATCH_SIZE]
                    )

                    warmup_batch = prepare_ai_batch(

                        warmup_frame,

                        transform
                    )

                    warmup_result = run_ai_batch(

                        model,

                        warmup_batch
                    )

                    del warmup_batch
                    del warmup_result

                (

                    predictions_df,

                    probabilities,

                    category_scores,

                    timing

                ) = evaluate_inference_chunk(

                    model,

                    transform,

                    model_name,

                    chunk_frame
                )

                manifest = save_inference_chunk(

                    model_name,

                    chunk_index,

                    predictions_df,

                    probabilities,

                    category_scores,

                    chunk_frame,

                    signature,

                    timing
                )

                new_chunks += 1

                total_new_predictions += (
                    len(chunk_frame)
                )

            model_tables.append(
                predictions_df
            )

            model_probability_parts.append(
                probabilities
            )

            model_score_parts.append(
                category_scores
            )

            model_timing_records.append(
                manifest["timing"]
            )

            progress.set_postfix({

                "images": end,

                "cached": cache_hits,

                "new": new_chunks
            })

        # ----------------------------------------------------
        # 9. VALIDATE COMPLETE MODEL RESULTS
        # ----------------------------------------------------

        model_predictions_df = pd.concat(

            model_tables,

            ignore_index=True
        )

        model_probabilities = np.concatenate(

            model_probability_parts,

            axis=0
        )

        model_category_scores = np.concatenate(

            model_score_parts,

            axis=0
        )

        validate_prediction_chunk(

            model_predictions_df,

            model_probabilities,

            model_category_scores,

            ai_inference_df,

            model_name
        )

        assert len(model_predictions_df) == 7360

        assert cache_hits + new_chunks == (
            AI_TOTAL_CHUNKS
        )

        # ----------------------------------------------------
        # 10. SAVE COMPLETE MODEL RESULTS
        # ----------------------------------------------------

        model_output_dir = (
            AI_PREDICTION_DIR / model_name
        )

        model_output_dir.mkdir(

            parents=True,

            exist_ok=True
        )

        model_predictions_df.to_parquet(

            model_output_dir / "predictions.parquet",

            index=False,

            compression="snappy"
        )

        np.savez_compressed(

            model_output_dir / "model_outputs.npz",

            probabilities=model_probabilities,

            category_scores=model_category_scores
        )

        model_predictions_df[
            IP_KEYS + ["split"]
        ].to_csv(

            model_output_dir / "output_row_order.csv",

            index=False
        )

        # Verify final saved outputs.

        restored_predictions = pd.read_parquet(

            model_output_dir / "predictions.parquet"
        )

        with np.load(

            model_output_dir / "model_outputs.npz",

            allow_pickle=False

        ) as arrays:

            np.testing.assert_array_equal(

                arrays["probabilities"],

                model_probabilities
            )

            np.testing.assert_array_equal(

                arrays["category_scores"],

                model_category_scores
            )

        pd.testing.assert_frame_equal(

            model_predictions_df,

            restored_predictions,

            check_exact=True
        )

        # ----------------------------------------------------
        # 11. MODEL SUMMARY
        # ----------------------------------------------------

        timing_df = pd.DataFrame(
            model_timing_records
        )

        total_inference_seconds = float(

            timing_df[
                "inference_seconds"
            ].sum()
        )

        total_preprocessing_seconds = float(

            timing_df[
                "preprocessing_seconds"
            ].sum()
        )

        model_summary = {

            "model": model_name,

            "architecture":
                AI_MODEL_CONFIGS[model_name][
                    "architecture"
                ],

            "images":
                len(model_predictions_df),

            "correct_predictions":
                int(
                    model_predictions_df[
                        "correct"
                    ].sum()
                ),

            "accuracy_pct":
                float(
                    model_predictions_df[
                        "correct"
                    ].mean() * 100
                ),

            "inference_seconds":
                total_inference_seconds,

            "preprocessing_seconds":
                total_preprocessing_seconds,

            "inference_ms_per_image":

                total_inference_seconds

                / AI_TOTAL_IMAGES

                * 1000,

            "inference_images_per_second":

                AI_TOTAL_IMAGES

                / total_inference_seconds,

            "peak_allocated_gpu_gb":

                (
                    torch.cuda.max_memory_allocated()
                    / 1024**3
                )

                if new_chunks > 0

                else None,

            "restored_chunks":
                cache_hits,

            "new_chunks":
                new_chunks,

            "current_run_seconds":

                time.perf_counter() - model_start,

            "signature":
                signature,

            "status": "PASSED"
        }

        with open(

            model_output_dir / "summary.json",

            "w",

            encoding="utf-8"

        ) as file:

            json.dump(

                model_summary,

                file,

                indent=2
            )

        full_model_records.append(
            model_summary
        )

        full_prediction_tables.append(
            model_predictions_df
        )

        print("\nModel completed:", model_name)

        print(

            "Accuracy:",

            round(
                model_summary["accuracy_pct"],
                4
            ),

            "%"
        )

        print("Restored checkpoints:", cache_hits)

        print("New checkpoints:", new_chunks)

        print("Output integrity: PASSED")

    finally:

        if model is not None:

            del model

        gc.collect()

        torch.cuda.empty_cache()


# ------------------------------------------------------------
# 12. COMBINE FIVE-MODEL RESULTS
# ------------------------------------------------------------

ai_full_predictions_df = pd.concat(

    full_prediction_tables,

    ignore_index=True
)

ai_full_summary_df = pd.DataFrame(
    full_model_records
)

assert len(ai_full_summary_df) == 5

assert len(ai_full_predictions_df) == 36800

assert ai_full_summary_df[
    "status"
].eq("PASSED").all()

assert not ai_full_predictions_df.duplicated(

    IP_KEYS + ["model"]

).any()

assert (

    ai_full_predictions_df
    .groupby("model")
    .size()
    .eq(7360)
    .all()
)

assert (

    ai_full_predictions_df
    .groupby(IP_KEYS)
    .size()
    .eq(5)
    .all()
)

assert (

    ai_full_predictions_df
    .groupby(IP_KEYS)["split"]
    .nunique()
    .eq(1)
    .all()
)

assert (

    total_new_predictions

    + total_restored_predictions

    == 36800
)

# ------------------------------------------------------------
# 13. SAVE COMBINED RESULTS
# ------------------------------------------------------------

combined_path = (

    AI_PREDICTION_DIR

    / "all_model_predictions.parquet"
)

ai_full_predictions_df.to_parquet(

    combined_path,

    index=False,

    compression="snappy"
)

ai_full_summary_df.to_csv(

    AI_TABLE_DIR / "full_benchmark_summary.csv",

    index=False
)

restored_combined_df = pd.read_parquet(
    combined_path
)

pd.testing.assert_frame_equal(

    ai_full_predictions_df,

    restored_combined_df,

    check_exact=True
)

# ------------------------------------------------------------
# 14. SPLIT COVERAGE
# ------------------------------------------------------------

ai_prediction_coverage_df = pd.crosstab(

    ai_full_predictions_df["model"],

    ai_full_predictions_df["split"]
)

for split, expected_count in (

    ai_experiment_config[
        "split_image_counts"
    ].items()
):

    assert ai_prediction_coverage_df[
        split
    ].eq(expected_count).all()

ai_prediction_coverage_df.to_csv(

    AI_TABLE_DIR / "prediction_split_coverage.csv"
)

# ------------------------------------------------------------
# 15. FINAL SUMMARY
# ------------------------------------------------------------

display(

    ai_full_summary_df[[

        "model",

        "images",

        "correct_predictions",

        "accuracy_pct",

        "inference_ms_per_image",

        "inference_images_per_second",

        "peak_allocated_gpu_gb",

        "restored_chunks",

        "new_chunks",

        "status"

    ]].round(4)
)

display(
    ai_prediction_coverage_df
)

print("\n" + "=" * 65)

print("FULL FIVE-MODEL BENCHMARK SUMMARY")

print("=" * 65)

print("Models evaluated:", len(ai_full_summary_df))

print("Images per model:", AI_TOTAL_IMAGES)

print("Total predictions:", len(ai_full_predictions_df))

print("New predictions:", total_new_predictions)

print("Restored predictions:", total_restored_predictions)

print("ImageNet probabilities saved:", 36800 * 1000)

print("Human category scores saved:", 36800 * 16)

print("Model output integrity: PASSED")

print("Experiment identity validation: PASSED")

print("Split coverage validation: PASSED")

print("Category mapping validation: PASSED")

print("Combined result integrity: PASSED")

print("Feature extraction repeated: 0")

print("Model weights updated: NO")

print(

    "Elapsed minutes:",

    round(

        (time.perf_counter() - benchmark_start)

        / 60,

        2
    )
)

print("\nFULL FIVE-MODEL BENCHMARK COMPLETED")
