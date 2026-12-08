from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageOps

# IMPORTANT:
# Do not import TensorFlow in this app. The CNN weights are exported by Colab
# to cnn_numpy_weights.npz and inference is implemented with NumPy only.
# This avoids Windows Device Guard blocking TensorFlow native runtime DLLs.

st.set_page_config(
    page_title="Fashion-MNIST | Dual Model Predictor",
    page_icon="👕",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

RF_CANDIDATES = [
    "random_forest.joblib", "random_forest.pkl",
    "rf_model.joblib", "rf_model.pkl", "ml_model.pkl",
]
CNN_NUMPY_CANDIDATES = [
    "cnn_numpy_weights.npz",
]
PREPROCESSOR_CANDIDATES = [
    "preprocessor.joblib", "preprocessor.pkl",
]

st.markdown(
    """
    <style>
      .hero-title {font-size:2.05rem;font-weight:800;line-height:1.2;margin-bottom:.2rem;}
      .hero-sub {color:var(--text-color);opacity:.72;margin-top:0;}
      div[data-testid="stMetric"] {
        background:rgba(128,128,128,.08);
        border:1px solid rgba(128,128,128,.18);
        border-radius:12px;
        padding:12px 14px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero-title">👕 Fashion-MNIST Dual Model Predictor</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="hero-sub">একই Image → Random Forest + CNN → Prediction ও Comparison</p>',
    unsafe_allow_html=True,
)


def find_model_file(candidates: list[str]) -> Optional[Path]:
    for name in candidates:
        path = MODEL_DIR / name
        if path.is_file():
            return path
    return None


def read_optional_bytes(path: Optional[Path]) -> Optional[bytes]:
    if path and path.is_file():
        return path.read_bytes()
    return None


@st.cache_resource(show_spinner="Random Forest model loading...")
def load_rf_from_bytes(model_bytes: bytes):
    return joblib.load(io.BytesIO(model_bytes))


@st.cache_resource(show_spinner="CNN NumPy weights loading...")
def load_cnn_weights_from_bytes(model_bytes: bytes):
    with np.load(io.BytesIO(model_bytes), allow_pickle=False) as data:
        weights = {key: data[key].copy() for key in data.files}

    required = [f"{kind}_{i}" for i in range(5) for kind in ("kernel", "bias")]
    missing = [key for key in required if key not in weights]
    if missing:
        raise ValueError(
            "CNN weights NPZ is incomplete. Missing keys: " + ", ".join(missing)
        )

    kernels = [weights[f"kernel_{i}"] for i in range(5)]
    biases = [weights[f"bias_{i}"] for i in range(5)]

    expected_kernel_shapes = [
        (3, 3, 1, 32),
        (3, 3, 32, 64),
        (3, 3, 64, 128),
        (7 * 7 * 128, 128),
        (128, 10),
    ]
    for i, (kernel, expected) in enumerate(zip(kernels, expected_kernel_shapes)):
        if tuple(kernel.shape) != expected:
            raise ValueError(
                f"CNN layer {i} has shape {kernel.shape}; expected {expected}. "
                "Export weights using the supplied Colab notebook."
            )

    return {"kernels": kernels, "biases": biases}


@st.cache_resource(show_spinner=False)
def load_preprocessor_from_bytes(preprocessor_bytes: bytes):
    return joblib.load(io.BytesIO(preprocessor_bytes))


def load_metrics_from_bytes(metrics_bytes: Optional[bytes]):
    if not metrics_bytes:
        return None
    try:
        return json.loads(metrics_bytes.decode("utf-8"))
    except Exception:
        return None


def load_demo_from_bytes(demo_bytes: Optional[bytes]):
    if not demo_bytes:
        return None, None
    try:
        with np.load(io.BytesIO(demo_bytes), allow_pickle=False) as data:
            return data["images"].copy(), data["labels"].copy()
    except Exception:
        return None, None


def rf_predict_probabilities(model, features: np.ndarray) -> np.ndarray:
    """Return probabilities in the fixed Fashion-MNIST class order 0..9."""
    raw = model.predict_proba(features)[0]
    aligned = np.zeros(len(CLASS_NAMES), dtype=np.float32)
    classes = getattr(model, "classes_", np.arange(len(raw)))
    for index, class_id in enumerate(classes):
        class_id = int(class_id)
        if 0 <= class_id < len(aligned):
            aligned[class_id] = float(raw[index])
    total = float(aligned.sum())
    if total > 0:
        aligned /= total
    return aligned


def conv2d_same_relu(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Keras Conv2D(same, stride=1) + ReLU using NumPy only."""
    kh, kw, in_channels, out_channels = kernel.shape
    if x.ndim != 3 or x.shape[2] != in_channels:
        raise ValueError(
            f"Conv input shape {x.shape} is incompatible with kernel {kernel.shape}"
        )

    pad_h = kh // 2
    pad_w = kw // 2
    padded = np.pad(
        x,
        ((pad_h, pad_h), (pad_w, pad_w), (0, 0)),
        mode="constant",
    )
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (kh, kw), axis=(0, 1)
    )
    # sliding_window_view shape: H, W, C, kh, kw
    windows = np.moveaxis(windows, 2, -1)  # H, W, kh, kw, C
    output = np.einsum(
        "hwklc,klco->hwo",
        windows,
        kernel,
        optimize=True,
    )
    output += bias.reshape(1, 1, out_channels)
    return np.maximum(output, 0.0).astype(np.float32, copy=False)


def max_pool_2x2(x: np.ndarray) -> np.ndarray:
    """Keras MaxPooling2D(2x2) with default valid padding."""
    height, width, channels = x.shape
    height2 = height // 2
    width2 = width // 2
    cropped = x[:height2 * 2, :width2 * 2, :]
    return cropped.reshape(
        height2, 2, width2, 2, channels
    ).max(axis=(1, 3))


def dense_relu(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return np.maximum(np.matmul(x, kernel) + bias, 0.0)


def predict_cnn_numpy(cnn_weights: dict, image_28: np.ndarray) -> np.ndarray:
    """
    NumPy inference for this notebook's exact CNN:
    Conv32 -> MaxPool -> Conv64 -> MaxPool -> Conv128 -> Flatten
    -> Dense128 -> Dropout (disabled at inference) -> Dense10 -> Softmax.
    """
    kernels = cnn_weights["kernels"]
    biases = cnn_weights["biases"]

    x = np.asarray(image_28, dtype=np.float32)
    if x.shape == (28, 28):
        x = x[..., np.newaxis]
    if x.shape != (28, 28, 1):
        raise ValueError(f"CNN input must be 28x28x1; received {x.shape}")

    x = conv2d_same_relu(x, kernels[0], biases[0])
    x = max_pool_2x2(x)
    x = conv2d_same_relu(x, kernels[1], biases[1])
    x = max_pool_2x2(x)
    x = conv2d_same_relu(x, kernels[2], biases[2])

    x = x.reshape(1, -1)
    x = dense_relu(x, kernels[3], biases[3])
    logits = np.matmul(x, kernels[4]) + biases[4]

    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probabilities = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    return probabilities[0].astype(np.float32)


def prepare_uploaded_image(uploaded_file, invert: bool = False) -> np.ndarray:
    pil_image = Image.open(uploaded_file).convert("L")
    pil_image = ImageOps.fit(
        pil_image,
        (28, 28),
        method=Image.Resampling.LANCZOS,
    )
    image = np.asarray(pil_image, dtype=np.uint8)
    if invert:
        image = 255 - image
    return image


# ---------------------------------------------------------------------
# Model source: project folder OR upload in sidebar
# ---------------------------------------------------------------------
disk_rf_path = find_model_file(RF_CANDIDATES)
disk_cnn_path = find_model_file(CNN_NUMPY_CANDIDATES)
disk_preprocessor_path = find_model_file(PREPROCESSOR_CANDIDATES)
disk_metrics_path = REPORT_DIR / "metrics.json"
disk_demo_path = MODEL_DIR / "demo_samples.npz"

disk_rf_bytes = read_optional_bytes(disk_rf_path)
disk_cnn_bytes = read_optional_bytes(disk_cnn_path)
disk_preprocessor_bytes = read_optional_bytes(disk_preprocessor_path)
disk_metrics_bytes = read_optional_bytes(disk_metrics_path)
disk_demo_bytes = read_optional_bytes(disk_demo_path)

disk_models_ready = bool(disk_rf_bytes and disk_cnn_bytes)

with st.sidebar:
    st.header("⚙️ Model settings")
    st.caption("models/ folder-এ trained files থাকলে App নিজে থেকে Load করবে।")
    source_options = ["Project folder", "Upload model files"]
    model_source = st.radio(
        "Model কোথা থেকে Load করবে?",
        source_options,
        index=0 if disk_models_ready else 1,
    )

    rf_upload = None
    cnn_upload = None
    preprocessor_upload = None
    metrics_upload = None
    demo_upload = None

    if model_source == "Upload model files":
        st.info(
            "Random Forest model এবং Colab থেকে Export করা CNN NumPy weights upload করো."
        )
        rf_upload = st.file_uploader(
            "Random Forest model (.joblib / .pkl)",
            type=["joblib", "pkl"],
            key="rf_upload",
        )
        cnn_upload = st.file_uploader(
            "CNN NumPy weights (.npz)",
            type=["npz"],
            key="cnn_numpy_upload",
        )
        preprocessor_upload = st.file_uploader(
            "Preprocessor (.joblib / .pkl) — optional",
            type=["joblib", "pkl"],
            key="preprocessor_upload",
        )
        metrics_upload = st.file_uploader(
            "metrics.json — optional",
            type=["json"],
            key="metrics_upload",
        )
        demo_upload = st.file_uploader(
            "demo_samples.npz — optional",
            type=["npz"],
            key="demo_upload",
        )

if model_source == "Project folder":
    rf_bytes = disk_rf_bytes
    cnn_bytes = disk_cnn_bytes
    preprocessor_bytes = disk_preprocessor_bytes
    metrics_bytes = disk_metrics_bytes
    demo_bytes = disk_demo_bytes
else:
    rf_bytes = rf_upload.getvalue() if rf_upload else None
    cnn_bytes = cnn_upload.getvalue() if cnn_upload else None
    preprocessor_bytes = preprocessor_upload.getvalue() if preprocessor_upload else None
    metrics_bytes = metrics_upload.getvalue() if metrics_upload else None
    demo_bytes = demo_upload.getvalue() if demo_upload else None

if not rf_bytes or not cnn_bytes:
    st.warning("দুটি Model ফাইল এখনো Load করা হয়নি।")
    st.markdown(
        """
        **Required files:**
        - `random_forest.joblib` — Random Forest model
        - `cnn_numpy_weights.npz` — CNN weights exported from Colab

        **গুরুত্বপূর্ণ:** `cnn_model.keras` সরাসরি এই Windows App-এ ব্যবহার করা হবে না।
        Colab-এর Converter Notebook দিয়ে সেটিকে `cnn_numpy_weights.npz`-এ Export করো।
        """
    )
    with st.expander("সঠিক Project folder structure"):
        st.code(
            "DualModel_FashionMNIST_Streamlit_Ready/\\n"
            "├── app.py\\n"
            "├── requirements.txt\\n"
            "├── models/\\n"
            "│   ├── random_forest.joblib\\n"
            "│   ├── cnn_numpy_weights.npz\\n"
            "│   ├── preprocessor.joblib  (optional)\\n"
            "│   └── demo_samples.npz     (optional)\\n"
            "└── reports/\\n"
            "    └── metrics.json        (optional)",
            language="text",
        )
    st.stop()

# ---------------------------------------------------------------------
# Load models and optional artifacts
# ---------------------------------------------------------------------
try:
    rf_model = load_rf_from_bytes(rf_bytes)
    cnn_weights = load_cnn_weights_from_bytes(cnn_bytes)

    if preprocessor_bytes:
        preprocessor = load_preprocessor_from_bytes(preprocessor_bytes)
    else:
        preprocessor = {"ml_image_size": 14}

    metrics_data = load_metrics_from_bytes(metrics_bytes)
    demo_images, demo_labels = load_demo_from_bytes(demo_bytes)

except Exception as exc:
    st.error("Model Load করতে সমস্যা হয়েছে। File format ও model version পরীক্ষা করো।")
    st.exception(exc)
    st.stop()

with st.sidebar:
    st.success("Random Forest ও CNN NumPy weights সফলভাবে Load হয়েছে।")
    st.caption(
        "Random Forest: "
        + (disk_rf_path.name if model_source == "Project folder" and disk_rf_path else (rf_upload.name if rf_upload else "Uploaded"))
    )
    st.caption(
        "CNN: "
        + (disk_cnn_path.name if model_source == "Project folder" and disk_cnn_path else (cnn_upload.name if cnn_upload else "Uploaded"))
    )
    st.caption("CNN inference engine: NumPy (TensorFlow ছাড়াই)")


# ---------------------------------------------------------------------
# Image input
# ---------------------------------------------------------------------
st.sidebar.divider()
st.sidebar.header("🖼️ Image input")

if demo_images is not None and len(demo_images) > 0:
    input_mode = st.sidebar.radio(
        "Image source",
        ["Built-in test sample", "Upload an image"],
    )
else:
    input_mode = "Upload an image"
    st.sidebar.caption("Demo sample file পাওয়া যায়নি; নিজের Image upload করো।")

image_28 = None
true_label = None
input_caption = ""

if input_mode == "Built-in test sample":
    sample_index = st.sidebar.number_input(
        "Test sample index",
        min_value=0,
        max_value=len(demo_images) - 1,
        value=0,
        step=1,
    )
    image_28 = demo_images[int(sample_index)].astype(np.uint8)
    true_label = int(demo_labels[int(sample_index)])
    input_caption = f"Fashion-MNIST test sample #{int(sample_index)}"
else:
    uploaded_image = st.sidebar.file_uploader(
        "Upload clothing image",
        type=["png", "jpg", "jpeg"],
        key="input_image",
    )
    invert_image = st.sidebar.checkbox(
        "Invert image (dark clothing on light background)",
        value=False,
    )
    if uploaded_image is None:
        st.info("বাম পাশের sidebar থেকে একটি PNG/JPG image upload করো।")
        st.stop()
    try:
        image_28 = prepare_uploaded_image(uploaded_image, invert_image)
        input_caption = uploaded_image.name
    except Exception as exc:
        st.error(f"Image পড়া যায়নি: {exc}")
        st.stop()

# ---------------------------------------------------------------------
# Predict with both models
# ---------------------------------------------------------------------
image_float = image_28.astype(np.float32) / 255.0
ml_image = image_float[::2, ::2]
ml_features = ml_image.reshape(1, -1)

try:
    rf_probabilities = rf_predict_probabilities(rf_model, ml_features)
    cnn_probabilities = predict_cnn_numpy(cnn_weights, image_float)
    if cnn_probabilities.shape[0] != 10:
        raise ValueError(
            f"CNN output has {cnn_probabilities.shape[0]} classes; expected 10."
        )
except Exception as exc:
    st.error("Prediction করার সময় সমস্যা হয়েছে।")
    st.exception(exc)
    st.stop()

rf_class = int(np.argmax(rf_probabilities))
cnn_class = int(np.argmax(cnn_probabilities))
rf_confidence = float(rf_probabilities[rf_class])
cnn_confidence = float(cnn_probabilities[cnn_class])

# ---------------------------------------------------------------------
# Prediction dashboard
# ---------------------------------------------------------------------
st.caption(f"Input image: {input_caption}")
image_col, result_col = st.columns([1, 2], gap="large")

with image_col:
    st.subheader("Input image")
    st.image(image_28, width=230, clamp=True)
    if true_label is not None:
        st.info(f"Actual class: **{CLASS_NAMES[true_label]}**")

with result_col:
    st.subheader("Two-model prediction")
    rf_col, cnn_col = st.columns(2)

    with rf_col:
        st.markdown("#### 🌳 Random Forest")
        st.metric("Predicted class", CLASS_NAMES[rf_class])
        st.metric("Confidence", f"{rf_confidence:.1%}")
        if true_label is not None:
            st.success("Correct") if rf_class == true_label else st.error("Incorrect")

    with cnn_col:
        st.markdown("#### 🧠 CNN")
        st.metric("Predicted class", CLASS_NAMES[cnn_class])
        st.metric("Confidence", f"{cnn_confidence:.1%}")
        if true_label is not None:
            st.success("Correct") if cnn_class == true_label else st.error("Incorrect")

    if rf_class == cnn_class:
        st.success(f"দুটি Model একমত: **{CLASS_NAMES[rf_class]}**")
    else:
        st.warning(
            f"দুটি Model-এর Prediction আলাদা — Random Forest: "
            f"**{CLASS_NAMES[rf_class]}**, CNN: **{CLASS_NAMES[cnn_class]}**"
        )

st.divider()
st.subheader("Class-wise probability comparison")

probability_df = pd.DataFrame({
    "Class": CLASS_NAMES,
    "Random Forest": rf_probabilities,
    "CNN": cnn_probabilities,
}).melt(
    id_vars="Class",
    var_name="Model",
    value_name="Probability",
)

probability_chart = px.bar(
    probability_df,
    x="Class",
    y="Probability",
    color="Model",
    barmode="group",
    title="Probability for each Fashion-MNIST class",
)
probability_chart.update_layout(
    yaxis_tickformat=".0%",
    xaxis_tickangle=-25,
    legend_title_text="",
)
st.plotly_chart(probability_chart, use_container_width=True)

# ---------------------------------------------------------------------
# Test-set performance comparison
# ---------------------------------------------------------------------
st.divider()
st.header("Model performance comparison")

if metrics_data:
    rf_metrics = metrics_data.get("random_forest", {})
    cnn_metrics = metrics_data.get("cnn", {})
    rows = []
    for key, label in [
        ("accuracy", "Accuracy"),
        ("precision_macro", "Precision (macro)"),
        ("recall_macro", "Recall (macro)"),
        ("f1_macro", "F1-score (macro)"),
    ]:
        rows.append({
            "Metric": label,
            "Random Forest": rf_metrics.get(key),
            "CNN": cnn_metrics.get(key),
        })

    metrics_df = pd.DataFrame(rows)
    st.dataframe(
        metrics_df.style.format({
            "Random Forest": "{:.2%}",
            "CNN": "{:.2%}",
        }, na_rep="N/A"),
        use_container_width=True,
        hide_index=True,
    )

    plot_df = metrics_df.melt(
        id_vars="Metric",
        var_name="Model",
        value_name="Score",
    ).dropna(subset=["Score"])

    if not plot_df.empty:
        metrics_chart = px.bar(
            plot_df,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            title="Test-set evaluation metrics",
        )
        metrics_chart.update_layout(yaxis_tickformat=".0%", legend_title_text="")
        st.plotly_chart(metrics_chart, use_container_width=True)

    st.caption(
        f"Dataset: {metrics_data.get('dataset', 'Fashion-MNIST')} | "
        f"Train samples: {metrics_data.get('train_samples', 'N/A')} | "
        f"Test samples: {metrics_data.get('test_samples', 'N/A')}"
    )
else:
    st.info(
        "Prediction ও probability comparison চলছে। Test-set Accuracy / Precision / "
        "Recall / F1 comparison দেখাতে `reports/metrics.json` রাখো অথবা sidebar থেকে upload করো।"
    )

with st.expander("About this application"):
    st.write(
        "একই 28×28 grayscale input image Random Forest এবং CNN—দুই model-এ পাঠানো হয়। "
        "Random Forest-এর জন্য image 14×14 downsample করা হয়; CNN full 28×28×1 input নেয়।"
    )
    st.write(
        "CNN inference NumPy দিয়ে করা হয়; এই Streamlit App-এ TensorFlow import লাগে না। "
        "Fashion-MNIST ছোট, centered grayscale clothing silhouette dataset। "
        "সাধারণ camera photo-তে background/cropping আলাদা হলে prediction কম নির্ভরযোগ্য হতে পারে।"
    )
