"""Multipage entry point for the ISIC-only research application."""

import streamlit as st

st.set_page_config(
    page_title="ISIC lesion research",
    page_icon=":material/dermatology:",
    layout="wide",
)

st.session_state.setdefault("isic_prediction", None)
st.session_state.setdefault("training_job", None)

page = st.navigation(
    [
        st.Page(
            "app_pages/inference.py",
            title="ISIC inference",
            icon=":material/dermatology:",
            default=True,
        ),
        st.Page(
            "app_pages/training.py",
            title="Train model",
            icon=":material/model_training:",
        ),
    ],
    position="top",
)
page.run()
