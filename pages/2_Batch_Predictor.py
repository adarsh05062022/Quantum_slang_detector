# pages/2_Dataset_Explorer.py
import streamlit as st
import pandas as pd
import io
import time
from typing import Callable, Dict, Any
import matplotlib.pyplot as plt

st.set_page_config(page_title="Batch Slang Prediction", layout="wide")

st.title("📁 Batch Slang Prediction")
st.write(
    "Upload a CSV, choose the column that contains text, and run batch slang detection. "
    "The page will add prediction columns and let you download the modified CSV."
)

# Try importing user-provided predict() (should return dict: {text, label, confidence, probs})
try:
    from predict import predict as model_predict  # user-provided function
    MODEL_AVAILABLE = True
except Exception:
    model_predict = None
    MODEL_AVAILABLE = False

# Demo fallback predictor (safe, deterministic heuristic)
def _dummy_predict(text: str) -> Dict[str, Any]:
    # simple heuristic to simulate a model
    slang_words = {"lol", "brb", "lmao", "lit", "yeet", "bro", "fam", "sus", "dope", "wtf", "omg"}
    toks = [t.strip(".,!?:;\"'").lower() for t in str(text).split()]
    slang_count = sum(1 for t in toks if t in slang_words)
    # probability grows with count but bounded
    p = min(0.99, 0.15 + 0.4 * slang_count)
    label = "slang" if p > 0.5 else "not_slang"
    # return in the same shape expected by your app
    return {"text": text, "label": label, "confidence": float(p), "probs": [1 - p, p]}

# File uploader
uploaded = st.file_uploader("Upload CSV (columns include a text column). If none, a small sample will be used.", type=["csv", "txt", "xlsx"])

# Provide a small sample dataset if none uploaded
@st.cache_data
def load_sample_df() -> pd.DataFrame:
    data = [
        {"tweet": "lol bro that party was lit", "meta": "sample1"},
        {"tweet": "I will be there shortly, thanks", "meta": "sample2"},
        {"tweet": "brb, getting food", "meta": "sample3"},
        {"tweet": "The experiment yielded interesting results", "meta": "sample4"},
        {"tweet": "that movie was dope fam", "meta": "sample5"},
    ]
    return pd.DataFrame(data)

# Read uploaded file or sample
if uploaded is not None:
    try:
        if str(uploaded.name).lower().endswith(".xlsx"):
            df = pd.read_excel(uploaded)
        else:
            df = pd.read_csv(uploaded)
        st.success("Dataset loaded.")
        uploaded_flag = True
    except Exception as e:
        st.error("Failed to read uploaded file — using sample dataset instead.")
        st.exception(e)
        df = load_sample_df()
        uploaded_flag = False
else:
    df = load_sample_df()
    st.info("No file uploaded — using a small sample dataset.")
    uploaded_flag = False

if df is None or df.shape[0] == 0:
    st.error("Empty dataset. Please upload a CSV with at least one row.")
    st.stop()

# Let user pick which column to run detection on
st.markdown("---")
st.subheader("1) Choose text column to analyze")
col_options = list(df.columns)
col_to_analyze = st.selectbox("Select the column containing the sentences/text to detect slang in:", options=col_options, index=0)

# Output column names
st.subheader("2) Output column names")
pred_label_col = st.text_input("Column name for predicted label", value="pred_label")
pred_prob_col = st.text_input("Column name for predicted slang probability (0-1)", value="pred_slang_prob")

# Option: choose a subset (optional)
st.subheader("3) Optional: run only on a subset")
run_all = st.checkbox("Run predictions on entire dataframe", value=True)
if not run_all:
    sample_frac = st.slider("Sample fraction to predict on (random sample)", min_value=0.01, max_value=1.0, value=0.1)
else:
    sample_frac = 1.0

st.markdown("---")
st.subheader("4) Run batch prediction")
col1, col2 = st.columns([1, 2])
with col1:
    st.write("Model status:")
    if MODEL_AVAILABLE:
        st.success("Using  `Detector Predict` function.")
    else:
        st.info("No function found — using demo heuristic predictor")

with col2:
    run_button = st.button("▶️ Run batch prediction", type="primary")

# Validation for chosen column
if col_to_analyze not in df.columns:
    st.error("Selected column not in DataFrame. Please re-upload or choose another column.")
    st.stop()

if run_button:
    # Copy df to avoid mutating original unexpectedly
    out_df = df.copy()

    # Prepare indices to run on
    if sample_frac < 1.0:
        run_df = out_df.sample(frac=sample_frac, random_state=42).copy()
        run_idx = run_df.index.tolist()
    else:
        run_idx = out_df.index.tolist()

    # Create empty columns if not present
    out_df[pred_label_col] = out_df.get(pred_label_col, pd.NA)
    out_df[pred_prob_col] = out_df.get(pred_prob_col, pd.NA)

    # Progress UI
    progress_bar = st.progress(0)
    status_text = st.empty()
    total = len(run_idx)
    if total == 0:
        st.warning("No rows selected for prediction (sample fraction may be too small).")
    else:
        # Choose predictor
        predictor: Callable[[str], Dict[str, Any]] = model_predict if MODEL_AVAILABLE else _dummy_predict

        # Run predictions row-by-row (memory friendly)
        for i, idx in enumerate(run_idx):
            text_value = out_df.at[idx, col_to_analyze]
            try:
                # model_predict may accept only text or may accept other shapes;
                # we assume it returns a dict with 'label' and 'probs' or 'confidence'
                res = predictor(text_value)
                if isinstance(res, dict):
                    label = res.get("label", None)
                    # Try to extract slang probability intelligently
                    probs = res.get("probs", None)
                    conf = res.get("confidence", None)
                    prob_slang = None
                    if isinstance(probs, (list, tuple)) and len(probs) >= 2:
                        # assuming [not_slang, slang]
                        try:
                            prob_slang = float(probs[1])
                        except Exception:
                            prob_slang = None
                    if prob_slang is None and conf is not None:
                        try:
                            prob_slang = float(conf)
                        except Exception:
                            prob_slang = None

                    # Fallback: if label is 'slang' but no probability, set 0.9, else 0.1
                    if prob_slang is None:
                        prob_slang = 0.9 if str(label).lower() == "slang" else 0.1

                else:
                    # If the predictor returned something else, fallback
                    label = "slang" if "lol" in str(text_value).lower() else "not_slang"
                    prob_slang = 0.5
            except Exception as e:
                # On exception, mark as unknown and continue
                label = "error"
                prob_slang = 0.0
                st.error(f"Prediction error on row {idx}: {e}")

            # Write predictions back
            out_df.at[idx, pred_label_col] = label
            out_df.at[idx, pred_prob_col] = float(prob_slang)

            # Update progress
            progress_bar.progress((i + 1) / total)
            status_text.text(f"Predicting row {i+1}/{total} (index {idx})")
            # small sleep so UI updates smoothly for demo; remove or reduce in production
            time.sleep(0.01)

        status_text.text("Done ✅")
        st.success(f"Completed predictions for {total} rows.")

        # If sample_frac < 1 we still offer full-run option now that user saw results
        if sample_frac < 1.0:
            st.info("You predicted on a random subset. To predict on the entire dataset, uncheck the sample option and run again.")

        # Preview results & stats
        st.markdown("---")
        st.subheader("Prediction preview (random sample)")
        st.dataframe(out_df[[col_to_analyze, pred_label_col, pred_prob_col]].sample(min(10, len(out_df))).reset_index(drop=True))

        st.markdown("---")
        st.subheader("Prediction summary")

        # 1) LABEL COUNTS
        try:
            counts = out_df[pred_label_col].value_counts(dropna=False)
            st.table(counts.rename_axis('pred_label').reset_index(name='count'))
        except Exception as e:
            st.warning("Could not compute label counts.")
            st.exception(e)

        # 2) SAFE PROBABILITY HANDLING
        try:
            # Convert to numbers safely (NA or invalid -> NaN)
            probs_series = pd.to_numeric(out_df[pred_prob_col], errors='coerce').dropna()

            if probs_series.empty:
                st.warning("No valid numeric probability values available for plotting.")
            else:
                st.write("Slang probability summary statistics:")
                st.write(probs_series.describe().round(4))

                # Histogram via matplotlib
                # Aesthetic histogram
                fig, ax = plt.subplots(figsize=(4.5, 2))

                # Main histogram
                ax.hist(
                    probs_series,
                    bins=15,
                    edgecolor="white",
                    linewidth=1.0,
                    color="#6C63FF",    # soft purple aesthetic
                    alpha=0.85,
                )

                # Title & labels
                ax.set_title("Slang Probability Distribution", fontsize=10, pad=6,color="#6C63FF")
                ax.set_xlabel("Probability", fontsize=9,color="#03FFFB")
                ax.set_ylabel("Count", fontsize=9,color="#03FFFB")

                # Clean theme
                ax.grid(axis='y', alpha=0.25)
                ax.set_facecolor((14/255, 17/255, 23/255, 0.7))             # soft light background
                fig.patch.set_facecolor("none")         # transparent outer

                # Make ticks smaller & subtle
                ax.tick_params(colors="#ffffff", labelsize=8)

                # Tight layout for clean spacing
                plt.tight_layout()

                st.pyplot(fig)

        except Exception as e:
            st.warning("Could not compute probability distribution.")
            st.exception(e)

        # Download modified CSV
        csv_buf = io.StringIO()
        out_df.to_csv(csv_buf, index=False)
        st.download_button("Download modified CSV with predictions", data=csv_buf.getvalue(), file_name="dataset_with_slang_predictions.csv", mime="text/csv")

        # Offer to replace original df in memory for further interaction
        st.session_state["last_batch_out"] = out_df

# If user already has last_batch_out in session (previous run), show quick preview and download
if "last_batch_out" in st.session_state:
    st.markdown("---")
    st.subheader("Last run results (in-memory)")
    last_df = st.session_state["last_batch_out"]
    st.dataframe(last_df.head(10))
    csv_buf2 = io.StringIO()
    last_df.to_csv(csv_buf2, index=False)
    st.download_button("Download last run CSV", data=csv_buf2.getvalue(), file_name="last_run_with_predictions.csv", mime="text/csv")

st.markdown("---")

