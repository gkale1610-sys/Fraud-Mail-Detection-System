import streamlit as st
import pandas as pd
from pathlib import Path
from src.model_utils import load_or_train_model, predict_email, evaluate_models

st.set_page_config(page_title="Fraud Mail Detection", page_icon="🛡️", layout="wide")
st.title("🛡️ Fraud Mail Detection System")
st.caption("Machine Learning + NLP | Detect suspicious and legitimate email text")

with st.sidebar:
    st.header("About the project")
    st.write("This application classifies email text as **Fraud / Phishing** or **Legitimate**.")
    st.info("This is an educational demonstration. Never rely on one model alone to decide whether an email is safe.")

model, vectorizer, metrics, dataset_size = load_or_train_model()

col1, col2, col3 = st.columns(3)
col1.metric("Training emails", dataset_size)
col2.metric("Logistic Regression accuracy", f"{metrics['Logistic Regression']['accuracy']:.1%}")
col3.metric("SVM accuracy", f"{metrics['SVM']['accuracy']:.1%}")

st.subheader("Check an email")
email_text = st.text_area(
    "Paste the email subject or message here:",
    height=180,
    placeholder="Example: Your account is locked. Click this link immediately to verify your password..."
)
if st.button("Detect Email", type="primary"):
    if not email_text.strip():
        st.warning("Please enter an email message first.")
    else:
        prediction, confidence = predict_email(email_text, model, vectorizer)
        if prediction == 1:
            st.error("⚠️ Result: Potential Fraud / Phishing Email")
        else:
            st.success("✅ Result: Likely Legitimate Email")
        st.write(f"Model confidence: **{confidence:.1%}**")
        st.caption("A prediction is not a guarantee. Check the sender, links, attachments and requests independently.")

st.divider()
st.subheader("Model performance comparison")
metric_df = pd.DataFrame(metrics).T
st.dataframe(metric_df.style.format("{:.3f}"), use_container_width=True)
st.bar_chart(metric_df[["accuracy", "precision", "recall", "f1_score"]])

with st.expander("How does this project work?"):
    st.markdown("""
    1. **Text preprocessing:** lowercase conversion, tokenization, stopword removal and lemmatization.
    2. **Vectorization:** TF-IDF converts email text into numeric features.
    3. **Model training:** Logistic Regression and Support Vector Machine (SVM) are trained.
    4. **Evaluation:** accuracy, precision, recall and F1-score are calculated on a held-out test set.
    """)
