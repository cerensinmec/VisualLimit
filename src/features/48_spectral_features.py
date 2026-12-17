# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 226

# ============================================================
# 48 — FREQUENCY DOMAIN & SPECTRAL FEATURE EXTRACTION
# VisualLimit
# ============================================================

import json
import time
import numpy as np
import pandas as pd

from scipy.fft import fft2, fftshift
from scipy.stats import linregress
from IPython.display import display

start = time.perf_counter()


# ============================================================
# 1. READINESS VALIDATION
# ============================================================

assert spatial_visualization_readiness[
    "spatial_visualization_ready"
]

assert spatial_statistics_readiness[
    "spatial_statistics_ready"
]

assert len(spatial_benchmark_df) == 7360

assert not spatial_benchmark_df.duplicated(
    IP_KEYS
).any()

assert spatial_benchmark_df[
    "human_trials"
].sum() == 29440

assert spatial_benchmark_df[
    "correct_responses"
].sum() == 17069

assert len(
    EXPECTED_PIXEL_KEYS
    | EXPECTED_SPATIAL_KEYS
) == 245


# ============================================================
# 2. SPECTRAL ANALYSIS CONFIGURATION
# ============================================================

SPECTRAL_STAGE = "spectral_features_v1"

SPECTRAL_PARAMETERS = {

    "radial_bins": 32,

    "orientation_bins": 12,

    "phase_bins": 18,

    "frequency_boundaries": [
        0.05,
        0.15,
        0.30
    ],

    "rolloff_thresholds": [
        0.50,
        0.85,
        0.95,
        0.99
    ],

    "slope_min_frequency": 0.02,

    "slope_max_frequency": 0.45,

    "epsilon": 1e-15
}

SPECTRAL_FEATURE_PATH = (
    SPECTRAL_TABLES_DIR
    / "001_spectral_features.csv"
)

SPECTRAL_BENCHMARK_PATH = (
    SPECTRAL_TABLES_DIR
    / "003_spectral_human_benchmark.csv"
)

SPECTRAL_READINESS_PATH = (
    SPECTRAL_DIR
    / "spectral_extraction_readiness.json"
)

print("=" * 70)
print("FREQUENCY DOMAIN & SPECTRAL FEATURE EXTRACTION")
print("=" * 70)

print("Images:", len(ip_benchmark_df))
print("Processing mode: Sequential")
print("Frequency unit: Cycles per pixel")
print("FFT normalization: Orthonormal")
print("Image resizing: Disabled")
print("Per-image intensity normalization: Disabled")


# ============================================================

# %% Original notebook cell 227
# 3. SPECTRAL HELPER FUNCTIONS
# ============================================================

def spectral_safe_ratio(
    numerator,
    denominator,
    epsilon=1e-15
):

    if abs(denominator) <= epsilon:
        return None

    return float(
        numerator / denominator
    )


def spectral_probability_entropy(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    positive = probabilities[
        probabilities > 0
    ]

    if positive.size == 0:
        return None

    return float(
        -np.sum(
            positive * np.log2(positive)
        )
    )


def spectral_summary(values, prefix):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if values.size == 0:

        return {
            f"{prefix}_mean": None,
            f"{prefix}_std": None,
            f"{prefix}_median": None,
            f"{prefix}_p95": None,
            f"{prefix}_max": None
        }

    return {

        f"{prefix}_mean":
            float(values.mean()),

        f"{prefix}_std":
            float(values.std()),

        f"{prefix}_median":
            float(np.median(values)),

        f"{prefix}_p95":
            float(np.percentile(values, 95)),

        f"{prefix}_max":
            float(values.max())
    }


# ============================================================

# %% Original notebook cell 228
# 4. FREQUENCY GRID CACHE
# ============================================================

from functools import lru_cache


@lru_cache(maxsize=16)
def spectral_frequency_grid(height, width):

    fy = fftshift(
        np.fft.fftfreq(height)
    )

    fx = fftshift(
        np.fft.fftfreq(width)
    )

    grid_x, grid_y = np.meshgrid(
        fx,
        fy
    )

    radius = np.sqrt(
        grid_x ** 2
        + grid_y ** 2
    )

    orientation = np.mod(
        np.arctan2(grid_y, grid_x),
        np.pi
    )

    dc_mask = (
        radius == 0
    )

    ac_mask = ~dc_mask

    return (
        radius,
        orientation,
        dc_mask,
        ac_mask
    )


# ============================================================
# 5. MAIN SPECTRAL FEATURE EXTRACTOR
# ============================================================

def extract_spectral_features(
    native,
    mode,
    rgb,
    gray,
    radial_bins,
    orientation_bins,
    phase_bins,
    frequency_boundaries,
    rolloff_thresholds,
    slope_min_frequency,
    slope_max_frequency,
    epsilon
):

    gray = np.asarray(
        gray,
        dtype=np.float64
    )

    height, width = gray.shape

    features = {}


    # --------------------------------------------------------
    # 5.1 TWO-DIMENSIONAL FOURIER TRANSFORM
    # --------------------------------------------------------

    fourier = fftshift(
        fft2(
            gray,
            norm="ortho",
            workers=1
        )
    )

    amplitude = np.abs(fourier)

    power = amplitude ** 2

    phase = np.angle(fourier)

    (
        radius,
        orientation,
        dc_mask,
        ac_mask
    ) = spectral_frequency_grid(
        height,
        width
    )

    total_power = float(
        power.sum()
    )

    dc_power = float(
        power[dc_mask].sum()
    )

    ac_power = float(
        power[ac_mask].sum()
    )

    spatial_energy = float(
        np.sum(gray ** 2)
    )


    # --------------------------------------------------------
    # 5.2 ENERGY AND PARSEVAL VALIDATION
    # --------------------------------------------------------

    parseval_error = abs(
        total_power - spatial_energy
    )

    parseval_relative_error = (
        parseval_error
        / max(spatial_energy, epsilon)
    )

    features.update({

        "spectral_total_power":
            total_power,

        "spectral_dc_power":
            dc_power,

        "spectral_ac_power":
            ac_power,

        "spectral_mean_power":
            float(power.mean()),

        "spectral_dc_ratio":
            spectral_safe_ratio(
                dc_power,
                total_power,
                epsilon
            ),

        "spectral_ac_ratio":
            spectral_safe_ratio(
                ac_power,
                total_power,
                epsilon
            ),

        "spectral_spatial_energy":
            spatial_energy,

        "spectral_parseval_error":
            float(parseval_error),

        "spectral_parseval_relative_error":
            float(parseval_relative_error)
    })


    # --------------------------------------------------------
    # 5.3 AMPLITUDE AND POWER STATISTICS
    # DC excluded
    # --------------------------------------------------------

    ac_amplitude = amplitude[ac_mask]

    ac_values = power[ac_mask]

    ac_radius = radius[ac_mask]

    ac_orientation = orientation[ac_mask]

    features.update(
        spectral_summary(
            ac_amplitude,
            "spectral_amplitude"
        )
    )

    features.update(
        spectral_summary(
            ac_values,
            "spectral_power"
        )
    )

    features.update(
        spectral_summary(
            np.log1p(ac_values),
            "spectral_log_power"
        )
    )


    # --------------------------------------------------------
    # 5.4 NORMALIZED AC POWER DISTRIBUTION
    # --------------------------------------------------------

    has_ac_energy = ac_power > epsilon

    probabilities = (
        ac_values / ac_power
        if has_ac_energy
        else np.zeros_like(ac_values)
    )

    entropy = (
        spectral_probability_entropy(
            probabilities
        )
        if has_ac_energy
        else None
    )

    features.update({

        "spectral_entropy":
            entropy,

        "spectral_entropy_normalized":
            float(
                entropy
                / np.log2(len(probabilities))
            )
            if entropy is not None
            else None,

        "spectral_energy_concentration":
            float(
                np.sum(probabilities ** 2)
            )
            if has_ac_energy
            else None
    })


    # --------------------------------------------------------
    # 5.5 SPECTRAL FLATNESS AND CREST
    # --------------------------------------------------------

    arithmetic_mean = float(
        ac_values.mean()
    )

    geometric_mean = float(
        np.exp(
            np.mean(
                np.log(
                    np.maximum(
                        ac_values,
                        epsilon
                    )
                )
            )
        )
    )

    features.update({

        "spectral_flatness":
            spectral_safe_ratio(
                geometric_mean,
                arithmetic_mean,
                epsilon
            ),

        "spectral_crest":
            spectral_safe_ratio(
                ac_values.max(),
                arithmetic_mean,
                epsilon
            )
    })


    # --------------------------------------------------------
    # 5.6 SPECTRAL CENTROID AND BANDWIDTH
    # --------------------------------------------------------

    if has_ac_energy:

        centroid = float(
            np.sum(
                ac_radius * probabilities
            )
        )

        bandwidth = float(
            np.sqrt(
                np.sum(
                    (ac_radius - centroid) ** 2
                    * probabilities
                )
            )
        )

        if bandwidth > epsilon:

            spectral_skewness = float(
                np.sum(
                    ((ac_radius - centroid)
                     / bandwidth) ** 3
                    * probabilities
                )
            )

            spectral_kurtosis = float(
                np.sum(
                    ((ac_radius - centroid)
                     / bandwidth) ** 4
                    * probabilities
                )
            )

        else:

            spectral_skewness = None
            spectral_kurtosis = None

    else:

        centroid = None
        bandwidth = None
        spectral_skewness = None
        spectral_kurtosis = None

    features.update({

        "spectral_centroid":
            centroid,

        "spectral_bandwidth":
            bandwidth,

        "spectral_skewness":
            spectral_skewness,

        "spectral_kurtosis":
            spectral_kurtosis
    })


    # --------------------------------------------------------
    # 5.7 SPECTRAL ROLL-OFF
    # --------------------------------------------------------

    sorted_indices = np.argsort(
        ac_radius
    )

    sorted_radius = ac_radius[
        sorted_indices
    ]

    cumulative_energy = np.cumsum(
        probabilities[sorted_indices]
    )

    for threshold in rolloff_thresholds:

        name = (
            f"spectral_rolloff_"
            f"{int(round(threshold * 100))}"
        )

        if has_ac_energy:

            index = np.searchsorted(
                cumulative_energy,
                threshold,
                side="left"
            )

            index = min(
                index,
                len(sorted_radius) - 1
            )

            features[name] = float(
                sorted_radius[index]
            )

        else:

            features[name] = None


    # --------------------------------------------------------
    # 5.8 FREQUENCY BAND ENERGY
    # --------------------------------------------------------

    b1, b2, b3 = frequency_boundaries

    band_masks = {

        "very_low":
            ac_radius < b1,

        "low":
            (ac_radius >= b1)
            & (ac_radius < b2),

        "mid":
            (ac_radius >= b2)
            & (ac_radius < b3),

        "high":
            ac_radius >= b3
    }

    band_powers = {}

    for band, mask in band_masks.items():

        band_power = float(
            ac_values[mask].sum()
        )

        band_powers[band] = band_power

        features[
            f"spectral_{band}_band_power"
        ] = band_power

        features[
            f"spectral_{band}_band_ratio"
        ] = spectral_safe_ratio(
            band_power,
            ac_power,
            epsilon
        )

        features[
            f"spectral_{band}_band_mean_power"
        ] = (
            float(ac_values[mask].mean())
            if mask.any()
            else None
        )

    features.update({

        "spectral_high_low_ratio":
            spectral_safe_ratio(
                band_powers["high"],
                band_powers["very_low"]
                + band_powers["low"],
                epsilon
            ),

        "spectral_mid_low_ratio":
            spectral_safe_ratio(
                band_powers["mid"],
                band_powers["very_low"]
                + band_powers["low"],
                epsilon
            ),

        "spectral_high_mid_ratio":
            spectral_safe_ratio(
                band_powers["high"],
                band_powers["mid"],
                epsilon
            )
    })


    # --------------------------------------------------------
    # 5.9 RADIAL POWER SPECTRUM
    # Full square Fourier grid
    # --------------------------------------------------------

    maximum_frequency = np.sqrt(0.5)

    radial_edges = np.linspace(
        0,
        maximum_frequency + epsilon,
        radial_bins + 1
    )

    radial_energy, _ = np.histogram(
        ac_radius,
        bins=radial_edges,
        weights=ac_values
    )

    radial_counts, _ = np.histogram(
        ac_radius,
        bins=radial_edges
    )

    radial_mean_power = np.divide(

        radial_energy,

        radial_counts,

        out=np.zeros(
            radial_bins,
            dtype=float
        ),

        where=radial_counts > 0
    )

    radial_centers = (
        radial_edges[:-1]
        + radial_edges[1:]
    ) / 2

    radial_distribution = (
        radial_energy / ac_power
        if has_ac_energy
        else np.zeros(radial_bins)
    )

    for index in range(radial_bins):

        features[
            f"spectral_radial_energy_{index:02d}"
        ] = (
            float(radial_distribution[index])
            if has_ac_energy
            else None
        )

        features[
            f"spectral_radial_mean_power_{index:02d}"
        ] = (
            float(radial_mean_power[index])
            if radial_counts[index] > 0
            else None
        )

    features[
        "spectral_radial_entropy"
    ] = (
        spectral_probability_entropy(
            radial_distribution
        )
        if has_ac_energy
        else None
    )

    features[
        "spectral_radial_peak_frequency"
    ] = (
        float(
            radial_centers[
                np.argmax(radial_energy)
            ]
        )
        if has_ac_energy
        else None
    )


    # --------------------------------------------------------
    # 5.10 LOG-LOG SPECTRAL SLOPE
    # Mean power per radial bin
    # --------------------------------------------------------

    slope_mask = (

        (radial_centers >= slope_min_frequency)

        & (radial_centers <= slope_max_frequency)

        & (radial_mean_power > epsilon)

        & (radial_counts > 0)
    )

    slope = None
    intercept = None
    r_squared = None

    if slope_mask.sum() >= 3:

        log_frequency = np.log10(
            radial_centers[slope_mask]
        )

        log_power = np.log10(
            radial_mean_power[slope_mask]
        )

        regression = linregress(
            log_frequency,
            log_power
        )

        slope = float(
            regression.slope
        )

        intercept = float(
            regression.intercept
        )

        r_squared = float(
            regression.rvalue ** 2
        )

    features.update({

        "spectral_slope":
            slope,

        "spectral_slope_intercept":
            intercept,

        "spectral_slope_r_squared":
            r_squared,

        "spectral_slope_valid_bins":
            int(slope_mask.sum())
    })


    # --------------------------------------------------------
    # 5.11 ORIENTATION ENERGY DISTRIBUTION
    # Axial orientation: 0 to 180 degrees
    # --------------------------------------------------------

    orientation_edges = np.linspace(
        0,
        np.pi,
        orientation_bins + 1
    )

    orientation_energy, _ = np.histogram(

        ac_orientation,

        bins=orientation_edges,

        weights=ac_values
    )

    orientation_distribution = (
        orientation_energy / ac_power
        if has_ac_energy
        else np.zeros(orientation_bins)
    )

    for index in range(orientation_bins):

        features[
            f"spectral_orientation_energy_{index:02d}"
        ] = (
            float(
                orientation_distribution[index]
            )
            if has_ac_energy
            else None
        )

    orientation_entropy = (
        spectral_probability_entropy(
            orientation_distribution
        )
        if has_ac_energy
        else None
    )

    orientation_vector = np.sum(

        probabilities

        * np.exp(
            2j * ac_orientation
        )
    )

    features.update({

        "spectral_orientation_entropy":
            orientation_entropy,

        "spectral_orientation_entropy_normalized":
            float(
                orientation_entropy
                / np.log2(orientation_bins)
            )
            if orientation_entropy is not None
            else None,

        "spectral_orientation_concentration":
            float(
                np.abs(orientation_vector)
            )
            if has_ac_energy
            else None,

        "spectral_dominant_orientation_deg":
            float(
                np.degrees(
                    np.mod(
                        np.angle(
                            orientation_vector
                        ) / 2,
                        np.pi
                    )
                )
            )
            if has_ac_energy
            and abs(orientation_vector) > epsilon
            else None
    })


    # --------------------------------------------------------
    # 5.12 FOURIER PHASE DISTRIBUTION
    # Exclude DC and negligible coefficients
    # --------------------------------------------------------

    phase_threshold = max(

        float(amplitude.max()) * 1e-12,

        epsilon
    )

    phase_mask = (
        ac_mask
        & (amplitude > phase_threshold)
    )

    valid_phase = phase[
        phase_mask
    ]

    phase_histogram, _ = np.histogram(

        valid_phase,

        bins=phase_bins,

        range=(-np.pi, np.pi)
    )

    phase_distribution = (
        phase_histogram
        / phase_histogram.sum()
        if phase_histogram.sum() > 0
        else np.zeros(phase_bins)
    )

    for index in range(phase_bins):

        features[
            f"spectral_phase_bin_{index:02d}"
        ] = (
            float(
                phase_distribution[index]
            )
            if valid_phase.size > 0
            else None
        )

    phase_entropy = (
        spectral_probability_entropy(
            phase_distribution
        )
        if valid_phase.size > 0
        else None
    )

    phase_vector = (
        np.mean(
            np.exp(1j * valid_phase)
        )
        if valid_phase.size > 0
        else None
    )

    phase_weights = power[
        phase_mask
    ]

    phase_weight_sum = float(
        phase_weights.sum()
    )

    weighted_phase_vector = (

        np.sum(
            phase_weights
            * np.exp(1j * valid_phase)
        ) / phase_weight_sum

        if phase_weight_sum > epsilon
        else None
    )

    features.update({

        "spectral_phase_entropy":
            phase_entropy,

        "spectral_phase_entropy_normalized":
            float(
                phase_entropy
                / np.log2(phase_bins)
            )
            if phase_entropy is not None
            else None,

        "spectral_phase_resultant_length":
            float(np.abs(phase_vector))
            if phase_vector is not None
            else None,

        "spectral_phase_circular_variance":
            float(
                1 - np.abs(phase_vector)
            )
            if phase_vector is not None
            else None,

        "spectral_phase_weighted_resultant_length":
            float(
                np.abs(weighted_phase_vector)
            )
            if weighted_phase_vector is not None
            else None,

        "spectral_phase_valid_ratio":
            float(
                valid_phase.size
                / ac_mask.sum()
            )
    })


    # --------------------------------------------------------
    # 5.13 FINAL RECORD VALIDATION
    # --------------------------------------------------------

    for name, value in features.items():

        if value is not None:

            if not np.isfinite(value):

                raise ValueError(
                    f"Non-finite feature: {name}"
                )

    return features


# ============================================================

# %% Original notebook cell 229
# 6. SYNTHETIC SPECTRAL VALIDATION
# ============================================================

test_size = 224

test_x = np.arange(test_size)

test_constant = np.full(
    (test_size, test_size),
    128,
    dtype=np.uint8
)

test_low_frequency = np.tile(

    np.round(
        127.5
        + 100 * np.sin(
            2 * np.pi * 4
            * test_x / test_size
        )
    ).astype(np.uint8),

    (test_size, 1)
)

test_high_frequency = np.tile(

    np.round(
        127.5
        + 100 * np.sin(
            2 * np.pi * 80
            * test_x / test_size
        )
    ).astype(np.uint8),

    (test_size, 1)
)

spectral_rng = np.random.default_rng(
    SEED
)

test_noise = spectral_rng.integers(
    0,
    256,
    size=(test_size, test_size),
    dtype=np.uint8
)

synthetic_images = {

    "Constant": test_constant,

    "Low-frequency sinusoid":
        test_low_frequency,

    "High-frequency sinusoid":
        test_high_frequency,

    "Uniform random noise":
        test_noise
}

synthetic_results = {}

for name, native in synthetic_images.items():

    rgb, gray = image_color_spaces(
        native,
        "L"
    )

    result = extract_spectral_features(

        native,

        "L",

        rgb,

        gray,

        **SPECTRAL_PARAMETERS
    )

    synthetic_results[name] = result

EXPECTED_SPECTRAL_KEYS = set(
    synthetic_results[
        "Low-frequency sinusoid"
    ].keys()
)

EXPECTED_SPECTRAL_COUNT = len(
    EXPECTED_SPECTRAL_KEYS
)

for name, result in synthetic_results.items():

    assert set(result) == (
        EXPECTED_SPECTRAL_KEYS
    )

    assert valid_feature_record(

        result,

        expected_count=
            EXPECTED_SPECTRAL_COUNT,

        expected_keys=
            EXPECTED_SPECTRAL_KEYS
    )

    assert result[
        "spectral_parseval_relative_error"
    ] < 1e-10

assert synthetic_results[
    "Constant"
]["spectral_ac_power"] < 1e-10

assert synthetic_results[
    "Constant"
]["spectral_centroid"] is None

assert synthetic_results[
    "Low-frequency sinusoid"
]["spectral_centroid"] < 0.05

assert synthetic_results[
    "High-frequency sinusoid"
]["spectral_centroid"] > 0.30

assert synthetic_results[
    "Low-frequency sinusoid"
]["spectral_centroid"] < synthetic_results[
    "High-frequency sinusoid"
]["spectral_centroid"]

assert synthetic_results[
    "Low-frequency sinusoid"
]["spectral_very_low_band_ratio"] > 0.95

assert synthetic_results[
    "High-frequency sinusoid"
]["spectral_high_band_ratio"] > 0.95

assert synthetic_results[
    "Uniform random noise"
]["spectral_entropy_normalized"] > 0.80

print("\nSYNTHETIC VALIDATION PASSED")

print(
    "Spectral features per image:",
    EXPECTED_SPECTRAL_COUNT
)

synthetic_validation_df = pd.DataFrame([
    {
        "test_image": name,
        "ac_power":
            result["spectral_ac_power"],
        "centroid":
            result["spectral_centroid"],
        "entropy_normalized":
            result["spectral_entropy_normalized"],
        "very_low_band_ratio":
            result["spectral_very_low_band_ratio"],
        "high_band_ratio":
            result["spectral_high_band_ratio"],
        "parseval_relative_error":
            result["spectral_parseval_relative_error"]
    }
    for name, result in synthetic_results.items()
])

display(
    synthetic_validation_df
)


# ============================================================

# %% Original notebook cell 230
# 7. CACHE-AWARE SPECTRAL WORKER
# ============================================================
def spectral_worker(row):

    path = Path(row["image_path"])

    features = cached_image_features(
        path,
        SPECTRAL_STAGE,
        extract_spectral_features,
        parameters=SPECTRAL_PARAMETERS,
        expected_count=EXPECTED_SPECTRAL_COUNT,
        expected_keys=EXPECTED_SPECTRAL_KEYS
    ).copy()

    features["image_path"] = str(path)

    return features
# ============================================================
# 8. REPRESENTATIVE IMAGE VALIDATION
# ============================================================

print("\nREPRESENTATIVE IMAGE VALIDATION")

spectral_sample_df = sequential_image_map(

    ip_samples_df,

    spectral_worker,

    description="Testing spectral extraction"
)

assert len(spectral_sample_df) == 12

assert spectral_sample_df[
    "status"
].eq("OK").all()

assert EXPECTED_SPECTRAL_KEYS.issubset(
    spectral_sample_df.columns
)

display(
    spectral_sample_df[[
        "dataset",
        "condition_normalized",
        "spectral_centroid",
        "spectral_entropy_normalized",
        "spectral_very_low_band_ratio",
        "spectral_high_band_ratio",
        "spectral_slope",
        "spectral_phase_entropy_normalized"
    ]]
)

print("\n✓ All representative images passed.")


# ============================================================

# %% Original notebook cell 231
# 9. FULL DATASET SPECTRAL EXTRACTION
# ============================================================

spectral_features_df = load_or_extract_features(
    frame=ip_benchmark_df,
    worker=spectral_worker,
    stage=SPECTRAL_STAGE,
    extractor=extract_spectral_features,
    parameters=SPECTRAL_PARAMETERS,
    expected_keys=EXPECTED_SPECTRAL_KEYS,
    description="Extracting spectral features"
)
cache_delta = {

    key: CACHE_STATS[key] - cache_before[key]

    for key in CACHE_STATS
}

spectral_failed_df = spectral_features_df.loc[

    spectral_features_df[
        "status"
    ].ne("OK")

].copy()

save_pixel_table(

    spectral_failed_df,

    SPECTRAL_TABLES_DIR
    / "002_spectral_processing_errors.csv"
)

if not spectral_failed_df.empty:

    display(
        spectral_failed_df.head(20)
    )

    raise RuntimeError(

        f"{len(spectral_failed_df)} "
        "spectral records failed."
    )

assert len(spectral_features_df) == 7360

assert not spectral_features_df.duplicated(
    IP_KEYS
).any()

assert EXPECTED_SPECTRAL_KEYS.issubset(
    spectral_features_df.columns
)


# ============================================================
# 10. SPECTRAL FEATURE QUALITY VALIDATION
# ============================================================

assert spectral_features_df[
    "spectral_parseval_relative_error"
].lt(1e-10).all()

assert spectral_features_df[
    "spectral_total_power"
].ge(0).all()

assert spectral_features_df[
    "spectral_ac_power"
].ge(0).all()

assert spectral_features_df[
    "spectral_dc_power"
].ge(0).all()

assert np.allclose(

    spectral_features_df[
        "spectral_total_power"
    ],

    spectral_features_df[
        "spectral_dc_power"
    ]

    + spectral_features_df[
        "spectral_ac_power"
    ],

    rtol=1e-10,

    atol=1e-10
)

spectral_ac_valid_mask = (

    spectral_features_df[
        "spectral_ac_power"
    ]

    > SPECTRAL_PARAMETERS["epsilon"]
)

spectral_total_valid_mask = (

    spectral_features_df[
        "spectral_total_power"
    ]

    > SPECTRAL_PARAMETERS["epsilon"]
)

band_ratio_columns = [

    "spectral_very_low_band_ratio",

    "spectral_low_band_ratio",

    "spectral_mid_band_ratio",

    "spectral_high_band_ratio"
]

radial_energy_columns = [

    f"spectral_radial_energy_{i:02d}"

    for i in range(
        SPECTRAL_PARAMETERS["radial_bins"]
    )
]

orientation_energy_columns = [

    f"spectral_orientation_energy_{i:02d}"

    for i in range(
        SPECTRAL_PARAMETERS["orientation_bins"]
    )
]

phase_histogram_columns = [

    f"spectral_phase_bin_{i:02d}"

    for i in range(
        SPECTRAL_PARAMETERS["phase_bins"]
    )
]

for columns in [

    band_ratio_columns,

    radial_energy_columns,

    orientation_energy_columns
]:

    valid_distributions = (
        spectral_features_df.loc[
            spectral_ac_valid_mask,
            columns
        ]
    )

    assert valid_distributions.notna().all().all()

    assert np.allclose(

        valid_distributions.sum(axis=1),

        1,

        atol=1e-8
    )

    assert (
        valid_distributions
        .ge(-1e-10)
        .all()
        .all()
    )

    assert (
        valid_distributions
        .le(1 + 1e-10)
        .all()
        .all()
    )


phase_valid_mask = (
    spectral_features_df[
        "spectral_phase_valid_ratio"
    ].gt(0)
)

valid_phase_distributions = (
    spectral_features_df.loc[
        phase_valid_mask,
        phase_histogram_columns
    ]
)

assert (
    valid_phase_distributions
    .notna()
    .all()
    .all()
)

assert np.allclose(

    valid_phase_distributions.sum(axis=1),

    1,

    atol=1e-8
)

assert np.allclose(

    spectral_features_df.loc[
        spectral_total_valid_mask,
        [
            "spectral_dc_ratio",
            "spectral_ac_ratio"
        ]
    ].sum(axis=1),

    1,

    atol=1e-8
)


# ------------------------------------------------------------
# 10.1 NORMALIZED FEATURE RANGES
# ------------------------------------------------------------

bounded_features = [

    "spectral_entropy_normalized",

    "spectral_flatness",

    "spectral_energy_concentration",

    "spectral_orientation_entropy_normalized",

    "spectral_orientation_concentration",

    "spectral_phase_entropy_normalized",

    "spectral_phase_resultant_length",

    "spectral_phase_circular_variance",

    "spectral_phase_weighted_resultant_length",

    "spectral_phase_valid_ratio",

    "spectral_slope_r_squared"
]

for feature in bounded_features:

    assert spectral_features_df[
        feature
    ].dropna().between(

        -1e-8,

        1 + 1e-8

    ).all(), feature


# ------------------------------------------------------------
# 10.2 SPECTRAL FREQUENCY RANGES
# ------------------------------------------------------------

frequency_features = [

    "spectral_centroid",

    "spectral_bandwidth",

    "spectral_rolloff_50",

    "spectral_rolloff_85",

    "spectral_rolloff_95",

    "spectral_rolloff_99",

    "spectral_radial_peak_frequency"
]

for feature in frequency_features:

    assert spectral_features_df[
        feature
    ].dropna().between(

        0,

        np.sqrt(0.5) + 1e-8

    ).all(), feature


rolloff_columns = [

    "spectral_rolloff_50",

    "spectral_rolloff_85",

    "spectral_rolloff_95",

    "spectral_rolloff_99"
]

rolloff_values = (
    spectral_features_df[
        rolloff_columns
    ]
    .dropna()
    .to_numpy()
)

assert (
    np.diff(
        rolloff_values,
        axis=1
    ) >= -1e-10
).all()


# ------------------------------------------------------------
# 10.3 MISSING AND INFINITE VALUE ANALYSIS
# ------------------------------------------------------------

spectral_numeric_df = (
    spectral_features_df[
        sorted(EXPECTED_SPECTRAL_KEYS)
    ]
    .apply(
        pd.to_numeric,
        errors="raise"
    )
)

assert not np.isinf(
    spectral_numeric_df.to_numpy(
        dtype=float
    )
).any()

spectral_quality_df = pd.DataFrame([
    {
        "feature": feature,

        "valid_values":
            int(
                spectral_features_df[
                    feature
                ].notna().sum()
            ),

        "missing_values":
            int(
                spectral_features_df[
                    feature
                ].isna().sum()
            ),

        "missing_pct":
            float(
                spectral_features_df[
                    feature
                ].isna().mean() * 100
            ),

        "unique_values":
            int(
                spectral_features_df[
                    feature
                ].nunique()
            ),

        "is_constant":
            bool(
                spectral_features_df[
                    feature
                ].nunique() <= 1
            )
    }

    for feature in sorted(
        EXPECTED_SPECTRAL_KEYS
    )
])

save_pixel_table(

    spectral_quality_df,

    SPECTRAL_TABLES_DIR
    / "004_spectral_feature_quality.csv"
)

print("\nSPECTRAL FEATURE QUALITY")

print(
    "Features:",
    len(spectral_quality_df)
)

print(
    "Constant features:",
    spectral_quality_df[
        "is_constant"
    ].sum()
)

print(
    "Undefined feature values:",
    spectral_quality_df[
        "missing_values"
    ].sum()
)

print(
    "Images with valid AC energy:",
    spectral_ac_valid_mask.sum()
)

print(
    "Maximum Parseval relative error:",
    spectral_features_df[
        "spectral_parseval_relative_error"
    ].max()
)

display(
    spectral_quality_df.head(15)
)


# ============================================================

# %% Original notebook cell 232
# 11. INTEGRATE PIXEL, SPATIAL AND SPECTRAL FEATURES
# ============================================================

PREVIOUS_FEATURE_KEYS = (

    EXPECTED_PIXEL_KEYS

    | EXPECTED_SPATIAL_KEYS
)

assert not (

    PREVIOUS_FEATURE_KEYS

    & EXPECTED_SPECTRAL_KEYS
)

ALL_IMAGE_FEATURE_KEYS = (

    EXPECTED_PIXEL_KEYS

    | EXPECTED_SPATIAL_KEYS

    | EXPECTED_SPECTRAL_KEYS
)

spectral_benchmark_df = (

    spatial_benchmark_df.merge(

        spectral_features_df.drop(
            columns=[
                "image_path",
                "status",
                "error"
            ]
        ),

        on=IP_KEYS,

        how="left",

        validate="one_to_one",

        indicator=True
    )
)

assert len(spectral_benchmark_df) == 7360

assert spectral_benchmark_df[
    "_merge"
].eq("both").all()

spectral_benchmark_df = (
    spectral_benchmark_df.drop(
        columns="_merge"
    )
)

assert not spectral_benchmark_df.duplicated(
    IP_KEYS
).any()

assert spectral_benchmark_df[
    "human_trials"
].sum() == 29440

assert spectral_benchmark_df[
    "correct_responses"
].sum() == 17069

assert ALL_IMAGE_FEATURE_KEYS.issubset(
    spectral_benchmark_df.columns
)

assert len(ALL_IMAGE_FEATURE_KEYS) == (

    245

    + EXPECTED_SPECTRAL_COUNT
)

assert spectral_benchmark_df[
    "dataset"
].nunique() == 6

assert spectral_benchmark_df[
    "category"
].nunique() == 16


# ============================================================

# %% Original notebook cell 233
# 12. SAVE SPECTRAL RESULTS
# ============================================================

save_pixel_table(

    spectral_features_df,

    SPECTRAL_FEATURE_PATH
)

save_pixel_table(

    spectral_benchmark_df,

    SPECTRAL_BENCHMARK_PATH
)

save_pixel_table(

    synthetic_validation_df,

    SPECTRAL_TABLES_DIR
    / "005_synthetic_spectral_validation.csv"
)

spectral_key_dtypes = {

    key: str

    for key in IP_KEYS
}

assert pd.read_csv(

    SPECTRAL_FEATURE_PATH,

    dtype=spectral_key_dtypes,

    low_memory=False

).shape == spectral_features_df.shape

assert pd.read_csv(

    SPECTRAL_BENCHMARK_PATH,

    dtype=spectral_key_dtypes,

    low_memory=False

).shape == spectral_benchmark_df.shape

spectral_saved_tables = [

    "001_spectral_features.csv",

    "002_spectral_processing_errors.csv",

    "003_spectral_human_benchmark.csv",

    "004_spectral_feature_quality.csv",

    "005_synthetic_spectral_validation.csv"
]

for filename in spectral_saved_tables:

    path = SPECTRAL_TABLES_DIR / filename

    assert path.is_file()

    assert path.stat().st_size > 0


# ============================================================

# %% Original notebook cell 234
# 13. SPECTRAL READINESS REPORT
# ============================================================

elapsed_seconds = (
    time.perf_counter() - start
)

spectral_readiness = {

    "spectral_extraction_ready":
        True,

    "synthetic_validation_passed":
        True,

    "representative_images_tested":
        len(spectral_sample_df),

    "images":
        len(spectral_features_df),

    "pixel_features_preserved":
        len(EXPECTED_PIXEL_KEYS),

    "spatial_features_preserved":
        len(EXPECTED_SPATIAL_KEYS),

    "spectral_features_per_image":
        EXPECTED_SPECTRAL_COUNT,

    "combined_feature_count":
        len(ALL_IMAGE_FEATURE_KEYS),

    "datasets":
        int(
            spectral_benchmark_df[
                "dataset"
            ].nunique()
        ),

    "categories":
        int(
            spectral_benchmark_df[
                "category"
            ].nunique()
        ),

    "conditions":
        int(
            spectral_benchmark_df[[
                "dataset",
                "condition_normalized"
            ]]
            .drop_duplicates()
            .shape[0]
        ),

    "human_trials":
        int(
            spectral_benchmark_df[
                "human_trials"
            ].sum()
        ),

    "correct_responses":
        int(
            spectral_benchmark_df[
                "correct_responses"
            ].sum()
        ),

    "failed_images":
        len(spectral_failed_df),

    "cache_hits":
        cache_delta["hits"],

    "cache_misses":
        cache_delta["misses"],

    "invalid_cache_records":
        cache_delta["invalid"],

    "cache_writes":
        cache_delta["writes"],

    "constant_spectral_features":
        int(
            spectral_quality_df[
                "is_constant"
            ].sum()
        ),

    "undefined_spectral_values":
        int(
            spectral_quality_df[
                "missing_values"
            ].sum()
        ),

    "images_with_valid_ac_energy":
        int(
            spectral_ac_valid_mask.sum()
        ),

    "fft_method":
        "2D FFT",

    "fft_normalization":
        "Orthonormal",

    "frequency_unit":
        "Cycles per pixel",

    "dc_excluded_from_distribution_metrics":
        True,

    "phase_negligible_coefficients_excluded":
        True,

    "parseval_validation_passed":
        True,

    "maximum_parseval_relative_error":
        float(
            spectral_features_df[
                "spectral_parseval_relative_error"
            ].max()
        ),

    "radial_energy_normalization_validated":
        True,

    "orientation_energy_normalization_validated":
        True,

    "frequency_band_normalization_validated":
        True,

    "phase_histogram_normalization_validated":
        True,

    "resize_applied":
        False,

    "per_image_intensity_normalization":
        False,

    "window_function_applied":
        False,

    "zero_padding_applied":
        False,

    "parameters":
        SPECTRAL_PARAMETERS,

    "saved_tables":
        len(spectral_saved_tables),

    "table_names":
        spectral_saved_tables,

    "elapsed_seconds":
        round(elapsed_seconds, 2),

    "next_phase":
        "Spectral feature statistical analysis"
}

SPECTRAL_READINESS_PATH.write_text(

    json.dumps(

        spectral_readiness,

        indent=2,

        ensure_ascii=False,

        allow_nan=False
    ),

    encoding="utf-8"
)


# ============================================================

# %% Original notebook cell 235
# 14. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("SPECTRAL FEATURE EXTRACTION SUMMARY")
print("=" * 70)

for key, value in spectral_readiness.items():

    if key not in [

        "parameters",

        "table_names"
    ]:

        print(
            f"{key:<45}: {value}"
        )

print("\nSAMPLE SPECTRAL FEATURES")

display(
    spectral_benchmark_df[[
        "dataset",
        "category",
        "condition_normalized",
        "spectral_ac_power",
        "spectral_centroid",
        "spectral_entropy_normalized",
        "spectral_very_low_band_ratio",
        "spectral_high_band_ratio",
        "spectral_slope",
        "spectral_phase_entropy_normalized",
        "human_accuracy_pct"
    ]].head(15)
)

print("\nSAVED TABLES")

for filename in spectral_saved_tables:

    print(
        "✓",
        filename
    )

print("\n✓ Synthetic frequency tests passed.")

print("✓ Fourier features extracted.")

print("✓ Radial power spectra calculated.")

print("✓ Frequency band energies calculated.")

print("✓ Fourier phase distributions calculated.")

print("✓ Parseval energy conservation validated.")

print("✓ Pixel and spatial features preserved.")

print("✓ Human benchmark integrated.")

print("✓ Original image dimensions preserved.")

print("\nNEXT: Spectral Feature Statistical Analysis")

print("=" * 70)
