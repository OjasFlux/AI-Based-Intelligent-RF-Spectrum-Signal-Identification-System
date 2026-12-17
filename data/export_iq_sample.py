from pathlib import Path
import numpy as np
import csv
import sys

# Run this script from the project root folder.
project_root = Path(__file__).resolve().parent
input_file = project_root / "data" / "processed" / "X_test.npy"
output_file = project_root / "data" / "processed" / "my_iq_input.csv"

if not input_file.exists():
    print(f"ERROR: Dataset file not found:\n{input_file}")
    print("Check that data/processed/X_test.npy exists.")
    sys.exit(1)

X = np.load(input_file, allow_pickle=False)
print("Dataset shape:", X.shape)
print("Dataset dtype:", X.dtype)

sample_index = 0
if X.ndim == 0 or X.shape[0] == 0:
    print("ERROR: Dataset is empty or has an unsupported shape.")
    sys.exit(1)
if sample_index >= X.shape[0]:
    print(f"ERROR: Sample index {sample_index} is out of range.")
    sys.exit(1)

sample = np.asarray(X[sample_index])

# Convert a supported sample representation into an (N, 2) I/Q array.
if np.iscomplexobj(sample):
    iq = np.column_stack((sample.real, sample.imag))
elif sample.ndim == 1:
    print("ERROR: Sample is real-valued and one-dimensional; cannot infer I/Q pairs.")
    print("Share the dataset shape and dtype shown above.")
    sys.exit(1)
elif sample.ndim == 2 and sample.shape[0] == 2:
    iq = sample.T
elif sample.ndim == 2 and sample.shape[1] == 2:
    iq = sample
elif sample.ndim == 3 and sample.shape[0] == 2 and sample.shape[-1] == 1:
    iq = sample[:, :, 0].T
elif sample.ndim == 3 and sample.shape[1] == 2 and sample.shape[-1] == 1:
    iq = sample[:, :, 0].T
else:
    print("ERROR: Unsupported sample shape:", sample.shape)
    print("Share the dataset shape and dtype shown above so the export can be adapted.")
    sys.exit(1)

if len(iq) < 128:
    print(f"ERROR: Sample has only {len(iq)} I/Q pairs; dashboard needs at least 128.")
    sys.exit(1)

iq = np.asarray(iq[:128], dtype=np.float32)
if not np.isfinite(iq).all():
    print("ERROR: Sample contains NaN or infinite values.")
    sys.exit(1)

output_file.parent.mkdir(parents=True, exist_ok=True)
with output_file.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["I", "Q"])
    writer.writerows(iq.tolist())

print(f"Export complete: {output_file}")
print("Upload this CSV file to your Streamlit dashboard.")
