import hashlib
import io
import os
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

# ============================================================
# RF Signal Intelligence — custom I/Q upload inference
# Built around the existing trained model; no retraining required.
# ============================================================
st.set_page_config(
    page_title="RF Signal Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data", "processed")
MODEL_CANDIDATES = [
    os.path.join(ROOT, "saved_models", "best_improved_cnn_classifier.keras"),
    os.path.join(ROOT, "models", "best_improved_cnn_classifier.keras"),
    os.path.join(ROOT, "models", "final_cnn_modulation_classifier.keras"),
    os.path.join(ROOT, "models", "best_cnn_modulation_classifier.keras"),
    os.path.join(ROOT, "models", "cnn_modulation_classifier.keras"),
]

# ---------- Styling ----------
st.markdown(
    """
<style>
:root { color-scheme: dark; }
.stApp {
    background: radial-gradient(ellipse at 50% -20%, #142a35 0%, #09131a 48%, #060c11 100%);
    color: #eaf2f6;
}
.block-container { max-width: 1580px; padding: 1rem 1.35rem 1.5rem; }
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { visibility: hidden; height: 0; }
h1,h2,h3,p,span,label { letter-spacing: .1px; }
.hero {
    display:flex; align-items:center; justify-content:space-between; gap:18px;
    padding: 17px 20px; margin: 0 0 14px;
    background: linear-gradient(110deg, rgba(14,36,47,.98), rgba(8,19,27,.95));
    border: 1px solid #214858; border-radius: 15px;
    box-shadow: 0 12px 34px rgba(0,0,0,.18);
}
.hero-title { font-size: clamp(20px, 2.2vw, 30px); font-weight: 800; line-height:1.15; color:#f4f8fa; }
.hero-sub { color:#9eb4bf; font-size:13px; margin-top:7px; }
.eyebrow { color:#39d9f3; font-size:11px; font-weight:800; letter-spacing:1.7px; margin-bottom:7px; }
.pill {
    display:inline-block; padding:7px 11px; border-radius:99px;
    background:#10372f; color:#71f0b1; border:1px solid #1d6c57;
    font-size:12px; font-weight:700; white-space:nowrap;
}
.section-card {
    background: linear-gradient(145deg, rgba(13,28,37,.97), rgba(9,19,26,.98));
    border:1px solid #1d3a48; border-radius:13px;
    padding:15px 16px 11px; margin-bottom:13px;
    box-shadow: 0 8px 22px rgba(0,0,0,.12);
}
.section-head { display:flex; align-items:center; justify-content:space-between; gap:10px; margin-bottom:10px; }
.section-title { font-size:15px; font-weight:800; color:#dceaf0; }
.section-kicker { color:#58d9ee; font-size:10px; letter-spacing:1.2px; font-weight:800; }
.muted { color:#8fa7b2; font-size:12px; }
.metric {
    background:#0d202a; border:1px solid #1b3d4b; border-radius:11px;
    padding:13px 14px; min-height:88px;
}
.metric-label { color:#8faab6; font-size:11px; text-transform:uppercase; letter-spacing:1px; }
.metric-value { color:#f1f7f9; font-size:23px; font-weight:800; margin-top:7px; line-height:1.1; }
.metric-note { color:#82a0ac; font-size:11px; margin-top:5px; }
.result-card {
    background: linear-gradient(135deg, #10352e, #0c2424);
    border:1px solid #23745c; border-radius:13px; padding:18px 20px;
}
.result-label { color:#9de8c8; text-transform:uppercase; letter-spacing:1.5px; font-size:11px; font-weight:800; }
.result-class { color:#6bf0a0; font-size:clamp(30px,3vw,42px); font-weight:900; line-height:1.1; margin:7px 0; }
.result-sub { color:#c2e9d9; font-size:12px; }
.bar-row { display:grid; grid-template-columns:70px 1fr 58px; gap:9px; align-items:center; margin:10px 0; font-size:12px; }
.bar-name { color:#c5d9e1; font-weight:600; }
.bar-track { height:7px; border-radius:99px; background:#1b343e; overflow:hidden; }
.bar-fill { height:100%; border-radius:99px; background:linear-gradient(90deg,#16b8d4,#69e99b); }
.bar-pct { color:#d8e8ed; text-align:right; font-variant-numeric:tabular-nums; }
.step { display:flex; gap:12px; align-items:flex-start; padding:10px 0; border-bottom:1px solid #1b333d; }
.step:last-child { border-bottom:none; }
.step-num { display:flex; align-items:center; justify-content:center; width:26px; height:26px; flex:0 0 26px; border-radius:8px; background:#123846; color:#6fe6f7; font-size:12px; font-weight:800; }
.step-name { color:#e6f0f4; font-size:13px; font-weight:700; }
.step-desc { color:#8fa8b3; font-size:11px; margin-top:3px; }
.small-note { color:#8ea5af; font-size:11px; line-height:1.45; }
div[data-testid="stSelectbox"] > div > div,
div[data-testid="stNumberInput"] input {
    background:#0d202a; color:#edf6f9; border-color:#2a4a58;
}
div[data-testid="stButton"] > button {
    background:#103d4b; color:#eafaff; border:1px solid #26748a;
    border-radius:9px; font-weight:700; min-height:40px;
}
div[data-testid="stButton"] > button:hover { background:#15566a; color:white; border-color:#36b7d4; }
div[data-testid="stExpander"] { border:1px solid #1d3a48; border-radius:10px; background:#0a171e; }
[data-testid="stPlotlyChart"], [data-testid="stImage"] { border-radius:8px; }
hr { border-color:#1c3945; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------- Model and class metadata ----------
@st.cache_resource(show_spinner=False)
def load_model():
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    for path in MODEL_CANDIDATES:
        if os.path.isfile(path):
            model = tf.keras.models.load_model(path, compile=False)
            return model, path
    return None, None


@st.cache_data(show_spinner=False)
def load_classes():
    path = os.path.join(DATA_DIR, "modulation_classes.npy")
    if not os.path.isfile(path):
        return None
    classes = np.load(path, allow_pickle=False)
    return np.asarray(classes).astype(str)


def extract_iq_array(array):
    """Convert supported user files into separate 1-D I and Q arrays."""
    arr = np.asarray(array)
    if np.iscomplexobj(arr):
        arr = np.asarray(arr)
        if arr.ndim != 1:
            raise ValueError("Complex I/Q input must be a one-dimensional array of at least 128 samples.")
        i = np.real(arr).astype(np.float32)
        q = np.imag(arr).astype(np.float32)
    else:
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(
                "Expected a 2-D real array shaped (2, N) or (N, 2), "
                "or a 1-D complex array containing N samples, where N >= 128."
            )
        if arr.shape[1] == 2 and arr.shape[0] >= 128:
            i, q = arr[:, 0], arr[:, 1]
        elif arr.shape[0] == 2 and arr.shape[1] >= 128:
            i, q = arr[0], arr[1]
        else:
            raise ValueError(
                f"Received shape {arr.shape}. Provide I/Q data shaped (2, N) or (N, 2), "
                "with N >= 128."
            )
        i = np.asarray(i, dtype=np.float32)
        q = np.asarray(q, dtype=np.float32)

    if len(i) < 128 or len(q) < 128:
        raise ValueError(
            f"Received {len(i)} samples. The trained model needs a window of 128 time samples; "
            "upload at least 128 I/Q pairs."
        )
    if not np.all(np.isfinite(i)) or not np.all(np.isfinite(q)):
        raise ValueError("The uploaded signal contains NaN or infinite values.")
    if not np.any(np.abs(i) + np.abs(q) > 0):
        raise ValueError("The uploaded I/Q signal is all zeros.")
    return i, q


def parse_uploaded_signal(uploaded_file):
    """Supported formats: .npy array or .csv with two numeric I/Q columns; files may contain 128+ samples."""
    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    raw = uploaded_file.getvalue()

    if suffix == ".npy":
        try:
            arr = np.load(io.BytesIO(raw), allow_pickle=False)
        except Exception as exc:
            raise ValueError(f"Could not read the NPY file: {exc}") from exc
        return extract_iq_array(arr), f"NumPy array ({np.asarray(arr).shape})"

    if suffix == ".csv":
        try:
            try:
                # First try without a header.
                arr = np.loadtxt(
                    io.BytesIO(raw),
                    delimiter=",",
                    dtype=np.float32,
                )
            except ValueError:
                # If a header exists, skip the first row.
                arr = np.loadtxt(
                    io.BytesIO(raw),
                    delimiter=",",
                    dtype=np.float32,
                    skiprows=1,
                )

            if arr.ndim != 2 or arr.shape[1] < 2:
                raise ValueError(
                    f"Expected two columns (I,Q), got shape {arr.shape}"
                )

            arr = arr[:, :2]

        except Exception as exc:
            raise ValueError(
                f"CSV parsing failed: {exc}. "
                "Please provide two numeric columns: I,Q."
            ) from exc

        return extract_iq_array(arr), f"CSV table ({np.asarray(arr).shape})"

    raise ValueError("Unsupported file type. Upload a .npy or .csv file.")


def normalize_iq_for_training(i, q):
    """Match preprocessing notebook: divide I and Q by max sqrt(I^2 + Q^2)."""
    magnitude = np.sqrt(i * i + q * q)
    scale = float(np.max(magnitude))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Cannot normalize this signal: its peak magnitude is zero or invalid.")
    return (i / scale).astype(np.float32), (q / scale).astype(np.float32), scale


def prepare_model_input(i_norm, q_norm, model):
    """Build a batch using the actual loaded model's declared input shape."""
    shape = model.input_shape
    if isinstance(shape, list):
        if len(shape) != 1:
            raise ValueError("This dashboard supports a single-input model only.")
        shape = shape[0]

    # The project's improved-CNN training notebook defines Input(shape=(128, 2)).
    expected = tuple(shape[1:])
    if expected == (128, 2):
        sample = np.stack([i_norm, q_norm], axis=-1)  # (128, 2), time x channels
    elif expected == (2, 128, 1):
        # Compatibility for the project's earlier Conv2D model only.
        sample = np.stack([i_norm, q_norm], axis=0)[..., np.newaxis]
    elif expected == (2, 128):
        sample = np.stack([i_norm, q_norm], axis=0)
    else:
        raise ValueError(
            f"Loaded model expects input shape {shape}; this upload adapter only supports "
            "(None, 128, 2), (None, 2, 128, 1), or (None, 2, 128). "
            "No automatic reshaping was attempted."
        )
    return np.expand_dims(sample, axis=0).astype(np.float32)


def run_prediction(i_norm, q_norm, model, classes):
    expected_outputs = model.output_shape[-1]
    if expected_outputs != len(classes):
        raise ValueError(
            f"Model has {expected_outputs} output classes but modulation_classes.npy "
            f"contains {len(classes)} labels. Please use the matching class-label file."
        )
    model_input = prepare_model_input(i_norm, q_norm, model)
    started = time.perf_counter()
    raw = np.asarray(model.predict(model_input, verbose=0)[0], dtype=np.float64)
    elapsed_ms = (time.perf_counter() - started) * 1000
    if raw.ndim != 1 or len(raw) != len(classes) or not np.all(np.isfinite(raw)):
        raise ValueError("The model returned invalid class scores.")
    # The trained model uses a softmax output. Normalize defensively only if needed.
    if np.any(raw < 0) or np.any(raw > 1) or not np.isclose(raw.sum(), 1.0, atol=1e-3):
        shifted = raw - np.max(raw)
        exp_scores = np.exp(shifted)
        raw = exp_scores / np.sum(exp_scores)
    best = int(np.argmax(raw))
    return str(classes[best]), float(raw[best]), raw.astype(np.float32), elapsed_ms, model_input.shape


def apply_plot_style(ax):
    ax.set_facecolor("#0b1a22")
    ax.tick_params(colors="#9eb4bf", labelsize=8)
    ax.xaxis.label.set_color("#9eb4bf")
    ax.yaxis.label.set_color("#9eb4bf")
    ax.title.set_color("#e8f3f7")
    for spine in ax.spines.values():
        spine.set_color("#284652")
    ax.grid(True, color="#29424c", alpha=.45, linewidth=.55)


def plot_iq(i, q, title, samples=300):
    n = min(samples, len(i))
    fig, ax = plt.subplots(figsize=(7.2, 2.55), dpi=110)
    fig.patch.set_facecolor("#0b1a22")
    ax.plot(np.arange(n), i[:n], lw=1.0, color="#37d5f2", label="I — In-phase")
    ax.plot(np.arange(n), q[:n], lw=1.0, color="#7ce59a", label="Q — Quadrature")
    ax.set_title(title, fontsize=10, pad=9)
    ax.set_xlabel("Sample index", fontsize=8)
    ax.set_ylabel("Amplitude", fontsize=8)
    apply_plot_style(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=8, labelcolor="#d7e7ed")
    fig.tight_layout(pad=1.3)
    return fig


def plot_spectrogram(signal, sample_rate=2.4e6):
    from scipy.signal import stft
    f, t, z = stft(
        signal,
        fs=sample_rate,
        nperseg=min(64, len(signal)),
        noverlap=min(48, max(0, len(signal) // 2)),
        return_onesided=False,
    )
    f = np.fft.fftshift(f)
    z = np.fft.fftshift(z, axes=0)
    power = 20 * np.log10(np.maximum(np.abs(z), 1e-10))
    fig, ax = plt.subplots(figsize=(7.2, 2.9), dpi=110)
    fig.patch.set_facecolor("#0b1a22")
    mesh = ax.pcolormesh(t * 1e3, f / 1e6, power, shading="auto", cmap="viridis")
    ax.set_title("Time–frequency view", fontsize=10, pad=9)
    ax.set_xlabel("Time (ms)", fontsize=8)
    ax.set_ylabel("Baseband frequency (MHz)", fontsize=8)
    apply_plot_style(ax)
    cb = fig.colorbar(mesh, ax=ax, pad=.02, fraction=.035)
    cb.ax.tick_params(colors="#9eb4bf", labelsize=7)
    cb.set_label("Relative power (dB)", color="#9eb4bf", fontsize=8)
    fig.tight_layout(pad=1.2)
    return fig


def plot_spectrum(signal, sample_rate=2.4e6):
    n = len(signal)
    window = np.hanning(n)
    fft = np.fft.fftshift(np.fft.fft(signal * window))
    freq = np.fft.fftshift(np.fft.fftfreq(n, d=1 / sample_rate))
    power = 20 * np.log10(np.maximum(np.abs(fft) / max(n, 1), 1e-10))
    fig, ax = plt.subplots(figsize=(7.2, 2.5), dpi=110)
    fig.patch.set_facecolor("#0b1a22")
    ax.plot(freq / 1e6, power, color="#f4c95d", lw=1.05)
    ax.set_title("Frequency spectrum (FFT)", fontsize=10, pad=9)
    ax.set_xlabel("Baseband frequency (MHz)", fontsize=8)
    ax.set_ylabel("Relative magnitude (dB)", fontsize=8)
    apply_plot_style(ax)
    fig.tight_layout(pad=1.2)
    return fig


def plot_constellation(i, q):
    n = min(1200, len(i))
    fig, ax = plt.subplots(figsize=(7.2, 2.5), dpi=110)
    fig.patch.set_facecolor("#0b1a22")
    ax.scatter(i[:n], q[:n], s=8, alpha=.7, color="#6fe5a0", edgecolors="none")
    ax.set_title("I/Q constellation", fontsize=10, pad=9)
    ax.set_xlabel("I", fontsize=8)
    ax.set_ylabel("Q", fontsize=8)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    apply_plot_style(ax)
    fig.tight_layout(pad=1.2)
    return fig


# ---------- Load the existing trained model and label mapping ----------
try:
    model, model_path = load_model()
except Exception as exc:
    model, model_path = None, None
    st.error(f"Could not load the trained model: {exc}")

try:
    classes = load_classes()
except Exception as exc:
    classes = None
    st.error(f"Could not load modulation class labels: {exc}")

if model is None:
    st.error(
        "No compatible trained model was found. Expected one of: "
        "`saved_models/best_improved_cnn_classifier.keras`, "
        "`models/best_improved_cnn_classifier.keras`, or the existing CNN model files in `models/`."
    )
    st.stop()

if classes is None:
    st.error(
        "The file `data/processed/modulation_classes.npy` is required to map model output indexes "
        "to modulation names. Restore this file from your project's preprocessing step."
    )
    st.stop()

# Check the trained model and label mapping before accepting any upload.
model_output_count = model.output_shape[-1]
if model_output_count != len(classes):
    st.error(
        f"Model output count ({model_output_count}) does not match the number of class labels "
        f"({len(classes)}). Use the class mapping saved with this exact model."
    )
    st.stop()

# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
      <div>
        <div class="eyebrow">SIGNAL INTELLIGENCE • MODULATION CLASSIFICATION</div>
        <div class="hero-title">AI-Based RF Spectrum Signal Identification</div>
        <div class="hero-sub">Upload an I/Q signal, inspect preprocessing, and identify its likely modulation using the existing trained CNN.</div>
      </div>
      <div class="pill">● USER-SUPPLIED SIGNAL</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- RF Signal Input Center ----------
st.markdown(
    '<div class="section-card"><div class="section-head"><div><div class="section-kicker">01 / INPUT SOURCE</div><div class="section-title">RF Signal Input Center</div></div><span class="pill">CUSTOM I/Q UPLOAD</span></div><div class="small-note">Upload at least 128 complex samples represented as I/Q pairs. Choose a 128-sample window from longer files. The dashboard validates the format and uses the model’s actual input shape; it does not resample or guess channel order.</div>',
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Upload I/Q samples",
    type=["npy", "csv"],
    help=(
        "Accepted: .npy with shape (2, N) or (N, 2), or a 1-D complex array; "
        ".csv with N rows and two numeric columns (I,Q). N must be at least 128. "
        "Choose a 128-sample window below."
    ),
    key="iq_upload",
)
sample_rate_mhz = st.number_input(
    "Sample rate (MHz) — for plot axes only",
    min_value=0.001,
    max_value=10000.0,
    value=2.4,
    step=0.1,
    help="This value changes plot frequency/time axes only; it does not resample the signal or affect CNN classification.",
)
st.markdown("</div>", unsafe_allow_html=True)

# Clear previous prediction when the user changes the file.
upload_signature = None
if uploaded_file is not None:
    uploaded_bytes = uploaded_file.getvalue()
    upload_signature = (
        uploaded_file.name,
        len(uploaded_bytes),
        hashlib.sha256(uploaded_bytes).hexdigest(),
    )
if st.session_state.get("upload_signature") != upload_signature:
    st.session_state.upload_signature = upload_signature
    st.session_state.pop("upload_result", None)

if uploaded_file is None:
    st.info(
        "Upload a supported I/Q file to begin. The classifier cannot infer modulation from an audio file, "
        "an RF recording without I/Q samples, or a spectrogram image."
    )
    st.markdown("### Preparing a compatible input file")
    with st.expander("CSV format example"):
        st.code("I,Q\n0.12,-0.08\n0.21,0.04\n...\n# at least 128 numeric rows", language="text")
        st.caption("Provide at least 128 numeric rows. The ellipsis above is explanatory, not literal file content; longer files can be windowed.")
    with st.expander("NumPy format example"):
        st.code(
            "import numpy as np\n\n# i and q must each contain at least 128 samples\ni = np.asarray(i, dtype=np.float32)\nq = np.asarray(q, dtype=np.float32)\niq = np.stack([i, q], axis=0)  # shape (2, 128)\nnp.save('my_iq_signal.npy', iq)",
            language="python",
        )
    st.stop()

try:
    (i_all, q_all), file_description = parse_uploaded_signal(uploaded_file)
except Exception as exc:
    st.error(f"Input validation failed: {exc}")
    st.stop()

max_window_start = len(i_all) - 128
if max_window_start > 0:
    window_start = st.slider(
        "Select 128-sample window start",
        min_value=0,
        max_value=max_window_start,
        value=0,
        step=1,
        help="The model was trained on 128 time samples. Choose which part of your longer recording to classify.",
    )
else:
    window_start = 0
    st.caption("This file contains exactly one model-sized window: 128 I/Q pairs.")

i_raw = np.asarray(i_all[window_start:window_start + 128], dtype=np.float32)
q_raw = np.asarray(q_all[window_start:window_start + 128], dtype=np.float32)
i_norm, q_norm, normalization_peak = normalize_iq_for_training(i_raw, q_raw)
classification_signature = (upload_signature, int(window_start))

if st.button("Classify uploaded signal", type="primary", use_container_width=False):
    try:
        result = run_prediction(i_norm, q_norm, model, classes)
        st.session_state.upload_result = {
            "filename": uploaded_file.name,
            "signature": classification_signature,
            "window_start": int(window_start),
            "prediction": result[0],
            "confidence": result[1],
            "probabilities": result[2],
            "inference_ms": result[3],
            "model_input_shape": tuple(result[4]),
            "normalized_i": i_norm.copy(),
            "normalized_q": q_norm.copy(),
            "raw_i": i_raw.copy(),
            "raw_q": q_raw.copy(),
            "scale": normalization_peak,
            "file_description": file_description,
            "sample_rate_hz": float(sample_rate_mhz) * 1e6,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }
    except Exception as exc:
        st.error(f"Classification failed: {exc}")

result = st.session_state.get("upload_result")
if result is None or result.get("signature") != classification_signature:
    st.warning("Input validated. Click **Classify uploaded signal** to run the trained CNN.")
    st.markdown("#### Uploaded input waveform")
    st.pyplot(plot_iq(i_raw, q_raw, "Uploaded I/Q waveform before normalization"), use_container_width=True)
    plt.close("all")
    st.stop()

# Use the stored result so a slider rerun does not force another prediction.
prediction = result["prediction"]
confidence = result["confidence"]
probabilities = result["probabilities"]
inference_ms = result["inference_ms"]
i_raw = result["raw_i"]
q_raw = result["raw_q"]
i_norm = result["normalized_i"]
q_norm = result["normalized_q"]
normalized_signal = i_norm + 1j * q_norm
sample_rate_hz = float(sample_rate_mhz) * 1e6

# ---------- Summary metrics ----------
m1, m2, m3, m4 = st.columns(4, gap="small")
for col, label, value, note in [
    (m1, "PREDICTED MODULATION", prediction, "Highest model score"),
    (m2, "MODEL SCORE", f"{confidence * 100:.2f}%", "Not a calibrated guarantee"),
    (m3, "INFERENCE TIME", f"{inference_ms:.1f} ms", "Single uploaded sample"),
    (m4, "INPUT LENGTH", f"{len(i_raw)} IQ pairs", "128 time steps expected"),
]:
    with col:
        st.markdown(
            f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

# ---------- Primary workflow: uploaded -> normalized -> prediction ----------
input_col, processed_col = st.columns([1, 1], gap="medium")
with input_col:
    st.markdown(
        '<div class="section-card"><div class="section-head"><div><div class="section-kicker">02 / UPLOADED INPUT</div><div class="section-title">User-provided I/Q waveform</div></div><span class="pill">UPLOAD</span></div><div class="small-note">These values come from the file you supplied. No dataset index is selected automatically.</div>',
        unsafe_allow_html=True,
    )
    st.pyplot(plot_iq(i_raw, q_raw, "Uploaded I/Q waveform", samples=128), use_container_width=True)
    plt.close("all")
    st.markdown(
        f'<div class="small-note">File: <b>{result["filename"]}</b> · Format: <b>{result["file_description"]}</b></div></div>',
        unsafe_allow_html=True,
    )

with processed_col:
    st.markdown(
        '<div class="section-card"><div class="section-head"><div><div class="section-kicker">03 / PREPROCESSING</div><div class="section-title">Normalized model input</div></div><span class="pill">CNN INPUT</span></div><div class="small-note">Matches the project preprocessing notebook: divide both I and Q by the peak magnitude, then arrange as time steps × channels.</div>',
        unsafe_allow_html=True,
    )
    st.pyplot(plot_iq(i_norm, q_norm, "Peak-normalized I/Q waveform", samples=128), use_container_width=True)
    plt.close("all")
    st.markdown(
        f'<div class="small-note">Peak magnitude before normalization: <b>{normalization_peak:.6g}</b> · Model tensor: <b>{result["model_input_shape"]}</b></div></div>',
        unsafe_allow_html=True,
    )

# ---------- Signal analysis ----------
st.markdown(
    '<div class="section-card"><div class="section-head"><div><div class="section-kicker">04 / SIGNAL ANALYSIS</div><div class="section-title">Analysis of the uploaded signal</div></div><div class="muted">Plots are based on the normalized uploaded IQ data</div></div>',
    unsafe_allow_html=True,
)
tab_spec, tab_fft, tab_constellation, tab_probs = st.tabs(
    ["Spectrogram", "Frequency spectrum", "Constellation", "Class probabilities"]
)
with tab_spec:
    st.caption("Time-frequency view of the normalized user-supplied I/Q signal.")
    st.pyplot(plot_spectrogram(normalized_signal, sample_rate=sample_rate_hz), use_container_width=True)
    plt.close("all")
with tab_fft:
    st.caption("FFT magnitude. Frequency-axis values depend on the sample rate you entered; this metadata is not inferred from the file.")
    st.pyplot(plot_spectrum(normalized_signal, sample_rate=sample_rate_hz), use_container_width=True)
    plt.close("all")
with tab_constellation:
    st.caption("I/Q scatter plot of the uploaded signal. It is not a demodulated symbol decision plot.")
    st.pyplot(plot_constellation(i_norm, q_norm), use_container_width=True)
    plt.close("all")
with tab_probs:
    st.caption("Model output scores for all modulation classes. These scores may not be calibrated probabilities.")
    for class_idx in np.argsort(probabilities)[::-1]:
        pct = float(probabilities[class_idx] * 100)
        st.markdown(
            f'<div class="bar-row"><div class="bar-name">{str(classes[class_idx])}</div><div class="bar-track"><div class="bar-fill" style="width:{max(0, min(100, pct)):.2f}%"></div></div><div class="bar-pct">{pct:.2f}%</div></div>',
            unsafe_allow_html=True,
        )
st.markdown("</div>", unsafe_allow_html=True)

# ---------- Explainable pipeline and technical details ----------
bottom_left, bottom_right = st.columns([1.15, .85], gap="medium")
with bottom_left:
    st.markdown(
        '<div class="section-card"><div class="section-kicker">05 / INFERENCE PIPELINE</div><div class="section-title" style="margin:5px 0 7px">How your file becomes a prediction</div>',
        unsafe_allow_html=True,
    )
    for n, title, desc in [
        ("1", "Upload and validate", "Read the user-provided I/Q file and verify I/Q channel structure and numeric values."),
        ("2", "Select and normalize a window", "Choose 128 samples, then divide I and Q by that window’s maximum magnitude."),
        ("3", "Arrange model tensor", "Convert the signal into the loaded model’s declared input layout."),
        ("4", "Classify modulation", "Run the existing CNN and map output scores to the saved modulation class names."),
    ]:
        st.markdown(
            f'<div class="step"><div class="step-num">{n}</div><div><div class="step-name">{title}</div><div class="step-desc">{desc}</div></div></div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

with bottom_right:
    st.markdown(
        '<div class="section-card"><div class="section-kicker">06 / RESULT SUMMARY</div><div class="section-title" style="margin:5px 0 12px">Classification result</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="result-card"><div class="result-label">Predicted modulation</div><div class="result-class">{prediction}</div><div class="result-sub">Model score: <b>{confidence * 100:.2f}%</b></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="small-note" style="margin-top:10px">Processed at {result["timestamp"]} · Inference {inference_ms:.2f} ms</div></div>', unsafe_allow_html=True)

with st.expander("System logs and technical details"):
    st.write(f"**Model file:** `{os.path.relpath(model_path, ROOT)}`")
    st.write(f"**Uploaded file:** `{result['filename']}`")
    st.write(f"**Parsed format:** {result['file_description']}")
    st.write(f"**Selected window start:** sample {result['window_start']}")
    st.write(f"**Model input shape:** `{model.input_shape}`")
    st.write(f"**Actual tensor sent to model:** `{result['model_input_shape']}`")
    st.write(f"**Class label file:** `data/processed/modulation_classes.npy`")
    st.write(f"**Normalization peak:** {result['scale']:.8g}")
    st.write(f"**Plot sample rate:** {sample_rate_hz / 1e6:.4g} MHz (user-provided metadata)")
    st.info(
        "This mode classifies uploaded digital I/Q samples. It does not directly accept a radio-frequency "
        "waveform, audio recording, or image. A live receiver still needs SDR capture integration. "
        "Predictions are limited to the modulation classes represented by this trained model."
    )

st.markdown(
    '<div style="text-align:center;color:#6f8792;font-size:11px;padding:10px 0 2px">AI-Based RF Spectrum Signal Identification System · Custom I/Q upload inference</div>',
    unsafe_allow_html=True,
)
