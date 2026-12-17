
import pickle
import csv
import random
from pathlib import Path

import numpy as np

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_PATH = (
    PROJECT_ROOT / "data" / "dataset" / "RML2016.10a_dict.pkl"
)

OUTPUT_DIR = PROJECT_ROOT / "testing" / "unlabeled_samples"

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

SAMPLES_PER_MODULATION = 10

# RadioML SNR groups (dB)
NOISE_GROUPS = {
    "low_noise": [10, 12],
    "medium_noise": [0, 2],
    "high_noise": [-10, -8],
}

RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

print("Loading RadioML dataset...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

with open(DATASET_PATH, "rb") as file:
    dataset = pickle.load(file, encoding="latin1")

print("Dataset loaded successfully.")

# --------------------------------------------------
# GET AVAILABLE MODULATIONS
# --------------------------------------------------

modulations = sorted(set(key[0] for key in dataset.keys()))

print("\nAvailable modulations:")
print(modulations)

# Private records: do not upload this file
ground_truth = []

# --------------------------------------------------
# EXTRACT SAMPLES BY SNR
# --------------------------------------------------

for group_name, snr_values in NOISE_GROUPS.items():

    group_dir = OUTPUT_DIR / group_name
    group_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nGenerating {group_name} samples...")

    sample_number = 1

    for modulation in modulations:

        candidates = []

        # Combine only the selected SNR groups
        for snr in snr_values:
            key = (modulation, snr)

            if key in dataset:
                data = dataset[key]

                for sample in data:
                    candidates.append((sample, snr))

        if not candidates:
            print(
                f"Skipping {modulation}: "
                f"no samples found at {snr_values}"
            )
            continue

        count = min(
            SAMPLES_PER_MODULATION,
            len(candidates)
        )

        selected = random.sample(candidates, count)

        for signal, original_snr in selected:

            signal = np.asarray(
                signal,
                dtype=np.float32
            )

            # RadioML samples normally have shape (2, 128)
            if signal.shape != (2, 128):
                raise ValueError(
                    f"Unexpected sample shape: {signal.shape}"
                )

            i_values = signal[0]
            q_values = signal[1]

            # Save unlabeled CSV: only I and Q
            filename = f"sample_{sample_number:04d}.csv"
            output_path = group_dir / filename

            iq_data = np.column_stack(
                (i_values, q_values)
            )

            np.savetxt(
                output_path,
                iq_data,
                delimiter=",",
                header="I,Q",
                comments="",
                fmt="%.8f"
            )

            # Keep labels separately for evaluation
            ground_truth.append({
                "filename": f"{group_name}/{filename}",
                "modulation": modulation,
                "snr_db": original_snr,
                "noise_category": group_name
            })

            sample_number += 1

    print(
        f"{group_name}: generated "
        f"{sample_number - 1} samples"
    )

# --------------------------------------------------
# SAVE PRIVATE GROUND TRUTH
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ground_truth_path = OUTPUT_DIR / "ground_truth_private.csv"

with open(
    ground_truth_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "filename",
            "modulation",
            "snr_db",
            "noise_category"
        ]
    )

    writer.writeheader()
    writer.writerows(ground_truth)

print("\n--------------------------------")
print("SAMPLE GENERATION COMPLETED")
print("--------------------------------")

print(f"Output folder: {OUTPUT_DIR}")
print(f"Total samples: {len(ground_truth)}")
print(f"Private labels: {ground_truth_path}")
