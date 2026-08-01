"""Explicit, user-triggered ISIC training page."""

from pathlib import Path

import streamlit as st
import torch

from skin_lesion.training_launcher import TrainingJob, launch_training

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "processed" / "manifest.csv"

OPTIONS = {
    "ResNet50": (
        ROOT / "config" / "isic_resnet50.toml",
        ROOT / "artifacts" / "isic-resnet50",
    ),
    "EfficientNet-B0": (
        ROOT / "config" / "isic_efficientnet_b0.toml",
        ROOT / "artifacts" / "isic-efficientnet-b0",
    ),
}

st.title("Train an ISIC-only model")
st.caption(
    "Training is never started automatically. This page launches it only after confirmation."
)

with st.container(horizontal=True):
    st.metric("Training images", "17,733", border=True)
    st.metric("Validation images", "3,800", border=True)
    st.metric("Test images", "3,798", border=True)
    st.metric("Classes", "8", border=True)

if not MANIFEST.exists():
    st.error(
        "The ISIC manifest is missing. Run "
        "`skin-lesion audit --data-root data/raw/isic2019` first.",
        icon=":material/error:",
    )

existing_job = st.session_state.get("training_job")
job_running = isinstance(existing_job, TrainingJob) and existing_job.process.poll() is None
if isinstance(existing_job, TrainingJob):
    return_code = existing_job.process.poll()
    if return_code is None:
        st.info(
            f"Training is running in the background (PID {existing_job.process.pid}).",
            icon=":material/progress_activity:",
        )
    elif return_code == 0:
        st.success("The training process finished successfully.", icon=":material/check_circle:")
    else:
        st.error(
            f"Training stopped with exit code {return_code}. Check the log below.",
            icon=":material/error:",
        )
    st.code(str(existing_job.log_path), language=None)

with st.form("training_form"):
    model_name = st.segmented_control(
        "Backbone",
        options=list(OPTIONS),
        default="ResNet50",
        help="Both presets use weighted sampling and staged fine-tuning.",
    )
    st.markdown(
        "**Preset:** 224x224 images · batch size 32 · 2 head epochs · 8 fine-tuning epochs · "
        "mixed precision · seed 42"
    )
    confirmed = st.checkbox(
        "I understand this will start a long-running CUDA training job and write model artifacts."
    )
    start = st.form_submit_button(
        "Start training",
        type="primary",
        icon=":material/model_training:",
        disabled=not MANIFEST.exists() or job_running,
    )

if start:
    if not confirmed:
        st.error(
            "Confirm that you want to start a GPU training job first.",
            icon=":material/error:",
        )
    elif job_running:
        st.error("A training job is already running.", icon=":material/error:")
    elif not torch.cuda.is_available():
        st.error("CUDA is required for a full training run.", icon=":material/error:")
    else:
        training_config, output_dir = OPTIONS[str(model_name)]
        try:
            job = launch_training(ROOT, training_config, output_dir)
            st.session_state.training_job = job
            st.success(
                f"Training started in the background with PID {job.process.pid}.",
                icon=":material/check_circle:",
            )
            st.code(" ".join(job.command), language="powershell")
            st.rerun()
        except (FileNotFoundError, OSError) as error:
            st.error(f"Training could not start: {error}", icon=":material/error:")

with st.expander("What the training run will do", icon=":material/info:"):
    st.markdown(
        """
        1. Load the duplicate-aware eight-class manifest.
        2. Initialize an ImageNet-pretrained backbone.
        3. Train the classifier head, then unfreeze the final feature stage.
        4. Select the checkpoint with the best validation macro F1.
        5. Evaluate accuracy, balanced accuracy, macro F1, AUROC, sensitivity, specificity,
           and confusion matrices on the held-out test split.
        """
    )
