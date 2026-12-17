
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

# Dataset location
DATASET_PATH = Path("data/dataset/RML2016.10a_dict.pkl")

# Output folder
OUTPUT_DIR = Path("testing/extracted_samples")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Number of samples per modulation
SAMPLES_PER_MODULATION = 10

# Reproducible random selection
rng = np.random.default_rng(42)

print("Loading RadioML dataset...")

with open(DATASET_PATH, "rb") as file:
    dataset = pickle.load(file, encoding="latin1")

# Find all modulation types
modulations = sorted(set(key[0] for key in dataset.keys()))

print("Available modulation types:")
print(modulations)

manifest = []

for modulation in modulations:

    # Collect samples from every SNR level
    samples = []

    for (mod, snr), data in dataset.items():
        if mod == modulation:
            samples.append(np.asarray(data))

    all_samples = np.concatenate(samples, axis=0)

    # Randomly select samples
    count = min(SAMPLES_PER_MODULATION, len(all_samples))
    indices = rng.choice(len(all_samples), count, replace=False)

    modulation_folder = OUTPUT_DIR / modulation
    modulation_folder.mkdir(parents=True, exist_ok=True)

    for number, index in enumerate(indices, start=1):

        iq_sample = all_samples[index]

        # RadioML format: (2, 128)
        i_values = iq_sample[0]
        q_values = iq_sample[1]

        # Save I/Q data as CSV
        df = pd.DataFrame({
            "I": i_values,
            "Q": q_values
        })

        filename = f"{modulation}_sample_{number}.csv"
        filepath = modulation_folder / filename

        df.to_csv(filepath, index=False)

        manifest.append({
            "modulation": modulation,
            "sample": number,
            "filename": str(filepath),
            "total_samples": len(i_values)
        })

    print(f"{modulation}: Extracted {count} samples")

# Save extraction details
pd.DataFrame(manifest).to_csv(
    OUTPUT_DIR / "sample_manifest.csv",
    index=False
)

print("\nExtraction completed!")
print("Total extracted samples:", len(manifest))
print("Output location:", OUTPUT_DIR.resolve())
