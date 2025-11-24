# app.py
import streamlit as st
from pathlib import Path
import json

logo_path = Path("assets\logo.png")   # Example local path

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
    .metric-grid {
        display: flex;
        gap: 12px;
        flex-wrap: wrap;
    }
    .small {
        font-size: 12px;
        color: #c7d2fe;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header
col1, col2 = st.columns([3, 1])
with col1:
    st.markdown('<div class="big-title">🧠 Quantum Slang Detector</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">BERT + RoBERTa + Quantum Hybrid — detect slang in text</div>', unsafe_allow_html=True)
    st.write(
        "Quick demo showing a production-looking interface for detecting slang. "
        "Use the **Detector** page to try predictions, and **Batch Predictor** to predict a column from a CSV file in Batch"
    )

with col2:
    
    st.image(str(logo_path) if logo_path.exists() else "https://avatars.githubusercontent.com/u/9919?s=200&v=4", width=120)

st.markdown("---")

# Project highlights cards
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📈 Performance")
    st.write("High-quality hybrid model combining BERT & RoBERTa feature fusion with a quantum-inspired layer.")
    # dynamic placeholder for Test F1 (falls back to static if metrics not available)
    try:
        metrics_path = Path("metrices/metrics.json")
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text())
            test_f1 = metrics.get("f1_slang", None)
            if test_f1 is not None:
                st.metric("Test F1", f"{test_f1*100:.2f}%")
            else:
                st.metric("Test F1", "—")
        else:
            st.metric("Test F1", "—")
    except Exception:
        st.metric("Test F1", "—")
    st.markdown('</div>', unsafe_allow_html=True)

with c2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🔬 Research")
    st.write("This model detects slang in text and provides confidence estimates for predictions.")
    st.markdown('</div>', unsafe_allow_html=True)
    
with c3:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🚀 Production Ready")
    st.write("Batch predictions, CSV upload, REST API-ready architecture, and clear UX for presentations.")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# Metrics section
st.header("Evaluation Metrics & Plots")
metrics_path = Path("metrices/metrics.json")
images_dir = Path("metrices")

if metrics_path.exists():
    try:
        metrics = json.loads(metrics_path.read_text())
    except Exception as e:
        st.error(f"Failed to load metrics.json: {e}")
        metrics = None
else:
    metrics = None

if metrics:
    # Key numbers
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
    k2.metric("Precision (slang)", f"{metrics.get('precision_slang', 0):.4f}")
    k3.metric("Recall (slang)", f"{metrics.get('recall_slang', 0):.4f}")
    k4.metric("F1 (slang)", f"{metrics.get('f1_slang', 0):.4f}")

    # show confusion matrix & roc/pr side-by-side
    a1, a2 = st.columns([1, 1])
    with a1:
        cm_file = images_dir / "confusion_matrix.png"
        if cm_file.exists():
            st.subheader("Confusion Matrix")
            st.image(str(cm_file), use_container_width=True)
        else:
            st.info("Confusion matrix image not found.")

    with a2:
        roc_file = images_dir / "roc_curve.png"
        if roc_file.exists():
            st.subheader("ROC Curve")
            st.image(str(roc_file), use_container_width=True)
        else:
            st.info("ROC image not found.")
        

    with a1:
        pr_file = images_dir / "pr_curve.png"
        if pr_file.exists():
            st.subheader("Precision-Recall")
            st.image(str(pr_file), use_container_width=True)
        else:
            st.info("Precision-Recall image not found.")

        
else:
    st.info("No metrics found in `metrices/metrics.json`. Run `evaluate_and_report.py` to generate metrics and images.")



st.markdown("---")

# Team / credits
st.subheader("Team & Credits")
col1, col2, col3 = st.columns([1, 2, 1])
with col1:
    st.image(str(logo_path) if logo_path.exists() else "https://avatars.githubusercontent.com/u/9919?s=200&v=4", width=120)

with col2:
    st.markdown("**Adarsh Dubey**  \nBERT + RoBERTa + Quantum Hybrid")
    st.markdown("Contributors: **Abhinav**")
with col3:
    st.write("")
    st.markdown("[Show Git Repo ](https://github.com/adarsh05062022/Quantum_slang_detector)")
