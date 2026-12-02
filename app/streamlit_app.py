"""Streamlit-приложение: автоматическая категоризация обращений в поддержку.

Запуск из корня проекта:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model import load_best_model_name, load_inference_bundle, predict_proba_texts  # noqa: E402

st.set_page_config(page_title="Support Ticket Categorization", page_icon="🎫")
st.title("Automatic Categorization of User Support Requests")
st.caption("Coursework: software system for automatic categorization of support tickets (English).")


@st.cache_resource
def load_bundle():
    name = load_best_model_name()
    return load_inference_bundle(name)


try:
    bundle = load_bundle()
except Exception as exc:  # артефакты не найдены -> понятная подсказка
    st.error("Trained model not found. Run the pipeline first: "
             "data_preprocessing.py -> baseline_models.py (see README).")
    st.exception(exc)
    st.stop()

st.sidebar.header("Model")
st.sidebar.write(f"Best model: **{bundle['name']}**")
st.sidebar.write(f"Categories: {len(bundle['label_encoder'].classes_)}")

text = st.text_area("Enter the support request (subject and description):", height=180,
                    placeholder="e.g. I cannot log in to my account, the password reset email never arrives.")

if st.button("Classify", type="primary"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        probs = predict_proba_texts(bundle, [text])[0]
        classes = bundle["label_encoder"].classes_
        order = probs.argsort()[::-1]
        st.subheader("Predicted category")
        st.success(f"{classes[order[0]]}  ({probs[order[0]] * 100:.1f}%)")

        df = pd.DataFrame({"Category": classes[order], "Probability": probs[order]})
        st.subheader("Probabilities for all categories")
        st.bar_chart(df.set_index("Category")["Probability"])
        st.dataframe(df.style.format({"Probability": "{:.2%}"}), hide_index=True)
