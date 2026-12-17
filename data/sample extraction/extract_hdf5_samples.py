
import h5py
import numpy as np
import pandas as pd
import random
from pathlib import Path

# ------------------------------------------------
# CONFIGURATION
# ------------------------------------------------

HDF5_PATH = Path(
    r"E:\Major_Project\GOLD_XYZ_OSC.0001_1024.hdf5"
)

OUTPUT_DIR = Path(
    r"E:\Major_Project\testing\hdf5_extracted_samples"
)

SAMPLES_PER_CLASS = 5
CHUNK_SIZE = 10000
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------
# STEP 1: READ SNR VALUES AND CREATE GROUPS
# ------------------------------------------------

print("Reading HDF5 dataset...")

with h5py.File(HDF5_PATH, "r") as f:

    X = f["X"]
    Y = f["Y"]
    Z = f["Z"]

    total_samples = X.shape[0]
    number_of_classes = Y.shape[1]

    print("Total samples:", total_samples)
    print("Number of classes:", number_of_classes)
    print("Signal shape:", X.shape)

    snr_values = np.unique(Z[:].reshape(-1))
    snr_values.sort()

    if len(snr_values) < 3:
        raise ValueError("Not enough distinct SNR values.")

    # Divide available SNR values into three groups.
    snr_groups = np.array_split(snr_values, 3)

    noise_categories = {
        "high_noise": snr_groups[0],
        "medium_noise": snr_groups[1],
        "low_noise": snr_groups[2]
    }

    for name, values in noise_categories.items():
        print(name, ":", values)

    # ------------------------------------------------
    # STEP 2: FIND SAMPLE INDICES
    # ------------------------------------------------

    candidates = {
        (class_id, group_name): []
        for class_id in range(number_of_classes)
        for group_name in noise_categories
    }

    print("\nFinding samples...")

    for start in range(0, total_samples, CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, total_samples)

        labels = np.argmax(Y[start:end], axis=1)
        snrs = Z[start:end].reshape(-1)

        for group_name, group_values in noise_categories.items():

            group_mask = np.isin(snrs, group_values)

            for class_id in range(number_of_classes):

                positions = np.where(
                    group_mask & (labels == class_id)
                )[0]

                if len(positions) > 0:
                    global_indices = (
                        positions + start
                    ).tolist()

                    candidates[(class_id, group_name)].extend(
                        global_indices
                    )

        if start % 100000 == 0:
            print(f"Scanned {end}/{total_samples} samples")

    # ------------------------------------------------
    # STEP 3: EXTRACT AND SAVE CSV FILES
    # ------------------------------------------------

    ground_truth = []

    print("\nExtracting I/Q samples...")

    for (class_id, group_name), indices in candidates.items():

        selected = random.sample(
            indices,
            min(SAMPLES_PER_CLASS, len(indices))
        )

        class_folder = (
            OUTPUT_DIR / group_name / f"class_{class_id:02d}"
        )

        class_folder.mkdir(parents=True, exist_ok=True)

        for number, index in enumerate(selected, start=1):

            signal = X[index]

            i_values = signal[:, 0]
            q_values = signal[:, 1]

            filename = f"sample_{number:03d}.csv"
            file_path = class_folder / filename

            pd.DataFrame({
                "I": i_values,
                "Q": q_values
            }).to_csv(file_path, index=False)

            actual_snr = int(Z[index][0])

            ground_truth.append({
                "filename": filename,
                "relative_path": str(
                    file_path.relative_to(OUTPUT_DIR)
                ),
                "class_index": class_id,
                "snr_db": actual_snr,
                "noise_category": group_name,
                "dataset_index": index
            })

    # Save ground truth separately.
    pd.DataFrame(ground_truth).to_csv(
        OUTPUT_DIR / "ground_truth_private.csv",
        index=False
    )

print("\n--------------------------------")
print("EXTRACTION COMPLETED")
print("--------------------------------")
print("Output folder:", OUTPUT_DIR)
print("Extracted samples:", len(ground_truth))
print("Ground truth: ground_truth_private.csv")
