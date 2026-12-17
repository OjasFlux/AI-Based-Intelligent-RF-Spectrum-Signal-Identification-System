from pathlib import Path
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
X_FILE = DATA_DIR / "X_test.npy"
Y_FILE = DATA_DIR / "y_test.npy"
CLASSES_FILE = DATA_DIR / "modulation_classes.npy"
OUTPUT_DIR = DATA_DIR / "demo_inputs"
NUM_FILES = 10
NUM_IQ_PAIRS = 128


def fail(message):
    print(f"\\nERROR: {message}")
    sys.exit(1)


def decode_label(y, index, class_names):
    if y is None:
        return ""
    item = np.asarray(y[index])
    if item.ndim == 0:
        raw = item.item()
        if class_names is not None:
            try:
                return str(class_names[int(raw)])
            except (ValueError, TypeError, IndexError):
                pass
        return str(raw)

    flat = item.reshape(-1)
    if flat.size == 1:
        raw = flat[0].item()
        if class_names is not None:
            try:
                return str(class_names[int(raw)])
            except (ValueError, TypeError, IndexError):
                pass
        return str(raw)

    if class_names is not None and flat.size == len(class_names):
        return str(class_names[int(np.argmax(flat))])
    return str(item.tolist())


def to_iq(sample):
    sample = np.asarray(sample)
    if np.iscomplexobj(sample) and sample.ndim == 1:
        return np.column_stack((sample.real, sample.imag))
    if sample.ndim == 2 and sample.shape[0] == 2:
        return sample.T
    if sample.ndim == 2 and sample.shape[1] == 2:
        return sample
    if sample.ndim == 3 and sample.shape[0] == 2 and sample.shape[-1] == 1:
        return sample[:, :, 0].T
    if sample.ndim == 3 and sample.shape[1] == 2 and sample.shape[-1] == 1:
        return sample[:, :, 0]
    fail(f"Unsupported individual sample shape: {sample.shape}. Send the printed X_test shape and dtype.")


def main():
    if not X_FILE.exists():
        fail(f"Dataset not found: {X_FILE}\\nSave this script in the project root folder.")

    X = np.load(X_FILE, allow_pickle=False)
    print("X_test shape:", X.shape)
    print("X_test dtype:", X.dtype)
    if X.ndim < 2 or len(X) == 0:
        fail("X_test.npy is empty or has an unsupported shape.")

    y = np.load(Y_FILE, allow_pickle=False) if Y_FILE.exists() else None
    class_names = np.load(CLASSES_FILE, allow_pickle=True) if CLASSES_FILE.exists() else None

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_DIR / "demo_manifest.csv"
    count = min(NUM_FILES, len(X))
    exported = 0

    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow(["file", "test_sample_index", "true_dataset_label"])
        for index in range(count):
            iq = np.asarray(to_iq(X[index]))
            if iq.ndim != 2 or iq.shape[1] != 2:
                fail(f"Sample {index} did not convert to an (N, 2) I/Q array: {iq.shape}.")
            if len(iq) < NUM_IQ_PAIRS:
                fail(f"Sample {index} has only {len(iq)} I/Q pairs; need {NUM_IQ_PAIRS}.")
            iq = np.asarray(iq[:NUM_IQ_PAIRS], dtype=np.float32)
            if not np.isfinite(iq).all():
                fail(f"Sample {index} contains NaN or infinite values.")

            filename = f"sample_{index + 1:02d}.csv"
            with (OUTPUT_DIR / filename).open("w", newline="", encoding="utf-8") as csv_file:
                csv_writer = csv.writer(csv_file)
                csv_writer.writerow(["I", "Q"])
                csv_writer.writerows(iq.tolist())

            label = decode_label(y, index, class_names) if y is not None else ""
            writer.writerow([filename, index, label])
            exported += 1

    print(f"\\nSuccess! Exported {exported} CSV files to:")
    print(OUTPUT_DIR)
    print(f"Label manifest: {manifest_path}")
    if y is None:
        print("NOTE: y_test.npy was not found; true labels are unavailable in the manifest.")
    if class_names is None:
        print("NOTE: modulation_classes.npy was not found; labels may be numeric.")
    print("Upload sample_01.csv, sample_02.csv, etc. to your Streamlit dashboard.")
    print("These are offline dataset samples, not live RF captures.")


if __name__ == "__main__":
    main()
