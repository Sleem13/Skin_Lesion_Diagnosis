"""ISIC-only single-image inference page."""

from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from skin_lesion.config import load_dataset_config
from skin_lesion.inference import (
    ImagePrediction,
    load_checkpoint_model,
    predict_image,
    select_device,
)

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "artifacts" / "isic-resnet50" / "best_model.pt"
DATASET_CONFIG = ROOT / "config" / "dataset.toml"


@st.cache_resource(show_spinner=False)
def load_runtime(
    prefer_cuda: bool,
) -> tuple[torch.nn.Module, tuple[str, ...], dict[str, object], torch.device]:
    """Cache the trained eight-class model once per compute preference."""
    device = select_device(prefer_cuda)
    model, class_names, training_config = load_checkpoint_model(CHECKPOINT, device)
    return model, class_names, training_config, device


dataset_config = load_dataset_config(DATASET_CONFIG)
st.session_state.setdefault("isic_prediction", None)

with st.sidebar:
    st.subheader("Runtime")
    compute_mode = st.segmented_control(
        "Compute device",
        options=["Auto", "CPU"],
        default="Auto",
        help="Auto uses CUDA when it is available.",
    )
    if torch.cuda.is_available() and compute_mode == "Auto":
        st.badge("CUDA ready", icon=":material/memory:", color="green")
        st.caption(torch.cuda.get_device_name(0))
    else:
        st.badge("CPU mode", icon=":material/computer:", color="blue")
    st.subheader("Active scope")
    st.metric("Classes", "8 ISIC", border=True)
    st.metric("Audited images", "25,331", border=True)
    if CHECKPOINT.exists():
        st.badge("ResNet50 checkpoint ready", icon=":material/check_circle:", color="green")
    st.caption("Lesion-centered dermoscopy only; no healthy-skin class")

st.title("ISIC lesion research classifier")
st.caption("Eight dermoscopic lesion classes with duplicate-aware train/validation/test splits.")
st.warning(
    "Research and education only - not a diagnostic or triage device. "
    "Do not use this output for medical decisions.",
    icon=":material/warning:",
)
st.warning(
    "**Unsupported inputs:** healthy skin, images without a visible centered lesion, and "
    "non-dermoscopic clinical photographs. The model has no healthy or unknown class and will "
    "otherwise force every image into one of its eight lesion classes.",
    icon=":material/block:",
)

if not CHECKPOINT.exists():
    st.info(
        "The ISIC-only model has not been trained yet. Use the **Train model** page when you are "
        "ready. The previous 14-class checkpoint is intentionally not loaded.",
        icon=":material/model_training:",
    )
else:
    with st.container(border=True):
        st.subheader("Analyze a dermoscopic image")
        with st.form("isic_prediction_form", border=False):
            uploaded = st.file_uploader(
                "Lesion-centered ISIC image",
                type=["jpg", "jpeg", "png", "webp"],
                max_upload_size=20,
                key="isic_image",
            )
            input_confirmed = st.checkbox(
                "I confirm this is a lesion-centered dermoscopic image. Healthy skin and "
                "no-lesion images are unsupported.",
                key="isic_scope_confirmed",
            )
            submitted = st.form_submit_button(
                "Compare supported lesion classes",
                type="primary",
                icon=":material/play_arrow:",
            )

    if submitted:
        if not input_confirmed:
            st.session_state.isic_prediction = None
            st.warning(
                "Input not analyzed. Confirm that it is a lesion-centered dermoscopic image. "
                "This model cannot determine whether skin is healthy or whether a lesion exists.",
                icon=":material/no_photography:",
            )
        elif uploaded is None:
            st.session_state.isic_prediction = None
            st.error("Upload an image before running the model.", icon=":material/error:")
        else:
            try:
                source = Image.open(uploaded).convert("RGB")
                with st.skeleton(height=420):
                    model, class_names, training_config, device = load_runtime(
                        compute_mode != "CPU"
                    )
                    class_domains = tuple(dataset_config.classes[name] for name in class_names)
                    st.session_state.isic_prediction = predict_image(
                        model,
                        source,
                        class_names,
                        class_domains,
                        device,
                        int(training_config["image_size"]),
                    )
            except (UnidentifiedImageError, OSError, ValueError, RuntimeError) as error:
                st.session_state.isic_prediction = None
                st.error(f"The image could not be analyzed: {error}", icon=":material/error:")

    prediction = st.session_state.isic_prediction
    if isinstance(prediction, ImagePrediction):
        st.subheader("Research output")
        st.warning(
            "This is a comparison among eight supported lesion classes, not lesion detection. "
            "If the image shows healthy skin or no centered lesion, discard this output even "
            "when its score is high.",
            icon=":material/report:",
        )
        with st.container(horizontal=True):
            st.metric("Most similar supported class", prediction.predicted_class, border=True)
            st.metric(
                "Relative softmax score",
                prediction.confidence,
                format="percent",
                border=True,
            )

        image_col, cam_col = st.columns(2)
        with image_col.container(border=True, height="stretch"):
            st.markdown("**Model input**")
            st.image(prediction.original, width="stretch", caption="Evaluation center crop")
        with cam_col.container(border=True, height="stretch"):
            st.markdown("**Predicted-class Grad-CAM**")
            st.image(prediction.gradcam, width="stretch")

        probability_frame = (
            pd.DataFrame(
                {
                    "Class": prediction.class_names,
                    "Probability": prediction.probabilities,
                }
            )
            .sort_values("Probability", ascending=False)
            .head(8)
        )
        with st.container(border=True):
            st.subheader("Relative scores across supported classes")
            st.bar_chart(
                probability_frame,
                x="Class",
                y="Probability",
                horizontal=True,
                sort="Probability",
                height=400,
            )
            st.dataframe(probability_frame, hide_index=True)
        st.warning(
            "Softmax scores are not calibrated certainty and cannot identify healthy or "
            "out-of-scope inputs. Grad-CAM does not prove clinically valid reasoning.",
            icon=":material/info:",
        )

with st.expander("ISIC limitations", icon=":material/clinical_notes:"):
    st.markdown(
        """
        - No prospective, external-hospital, demographic, calibration, or regulatory validation.
        - Skin-tone metadata and subgroup fairness evaluation are unavailable.
        - Duplicate detection reduces leakage but cannot correct label noise.
        - There is no healthy-skin, no-lesion, unknown, or out-of-distribution class.
        - A high softmax score does not establish that the input belongs to a supported class.
        - Current results are retrospective and do not establish real-world clinical performance.
        """
    )
