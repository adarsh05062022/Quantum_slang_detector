# app.py
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Quantum Slang Detector — Home", layout="wide")

# Simple CSS for nicer look
st.markdown(
    """
    <style>
    .reportview-container {
        background: linear-gradient(180deg, #0f172a 0%, #081029 100%);
        color: #dbeafe;
    }
    .big-title {
        font-size:42px;
        font-weight:700;
        color: #a78bfa;
    }
    .subtitle {
        color: #93c5fd;
        margin-bottom: 12px;
    }
    .card {
        background: rgba(255,255,255,0.03);
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 8px 20px rgba(0,0,0,0.4);
    }
    .muted {
        color: #9ca3af;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header
col1, col2 = st.columns([3, 1])
with col1:
    st.markdown('<div class="big-title">🧠 Quantum Slang Detector</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">BERT + RoBERTa + Quantum Hybrid — detect and explain slang in text</div>', unsafe_allow_html=True)
    st.write(
        "Quick demo showing a production-looking interface for detecting slang. "
        "Use the **Detector** page to try predictions, and **Dataset Explorer** to inspect the training data."
    )

with col2:
    st.image("https://raw.githubusercontent.com/adarshdubey/assets/main/quantum-slang-logo.png"
             if Path("assets/quantum-slang-logo.png").exists() else
             "https://avatars.githubusercontent.com/u/9919?s=200&v=4",
             width=120)

st.markdown("---")

# Project highlights cards
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📈 Performance")
    st.write("High-quality hybrid model combining BERT & RoBERTa feature fusion with a quantum-inspired layer.")
    st.metric("Test F1", "96.1%")
    st.markdown('</div>', unsafe_allow_html=True)

with c2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🔬 Research")
    st.write("Explainability (SHAP/LIME), attention visualizations, and corpus analysis.")
    st.markdown('</div>', unsafe_allow_html=True)

with c3:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🚀 Production Ready")
    st.write("Batch predictions, CSV upload, REST API-ready architecture, and clear UX for presentations.")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# Quick links / instructions
st.header("How to use this demo")
st.write(
    """
- Open **Detector** to input sentences and see probability, highlights and a confidence gauge.  
- Open **Batch Predictor** to inspect dataset statistics, batch prediction from any dataset, and download modified dataset.  
"""
)

st.markdown("---")

# Team / credits
st.subheader("Team & Credits")
col1, col2, col3 = st.columns([1, 2, 1])
with col1:
    st.image("https://avatars.githubusercontent.com/u/9919?s=200&v=4", width=80)
with col2:
    st.markdown("**Adarsh Dubey**  \nBERT + RoBERTa + Quantum Hybrid")
    st.markdown("Contributors: Your Name, Collaborator")
with col3:
    st.write("")
    st.link_button("Show Repo Tips", "https://github.com/adarsh05062022/Quantum_slang_detector")