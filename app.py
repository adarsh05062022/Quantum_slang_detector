# app.py
import streamlit as st
from predict import predict  # must return a dict: {text, label, confidence, probs}

st.set_page_config(page_title="Quantum Slang Detector", layout="centered")
st.title("🧠 Quantum Slang Detector")
st.write("Enter a sentence below to detect if it contains slang words.")

# --- Input & Submit (form prevents partial reruns) ---
with st.form("slang_form", clear_on_submit=False):
    user_input = st.text_area(
        "Enter text here:",
        placeholder="Type something like 'lol bro this is fun'",
        height=150
    )
    submitted = st.form_submit_button("🔍 Predict")

if submitted:
    if not user_input or user_input.strip() == "":
        st.warning("Please enter some text before predicting.")
    else:
        with st.spinner("Analyzing..."):
            try:
                result = predict(user_input)  # should return dict
            except Exception as e:
                st.error("Prediction failed due to an exception.")
                st.exception(e)
                result = None

        # --- Validate and render ---
        if not result or not isinstance(result, dict):
            st.error("Prediction returned no result.")
        else:
            # Validate expected keys
            missing_keys = [k for k in ("text", "label", "confidence", "probs") if k not in result]
            if missing_keys:
                st.error(f"Prediction result missing keys: {missing_keys}")
            else:
                st.subheader("Prediction Result:")
                st.markdown(f"**Input:** {result.get('text','')}")
                st.markdown(f"**Prediction:** `{result.get('label','')}`")

                # Confidence formatting guard
                try:
                    conf_val = float(result.get("confidence", 0.0))
                except Exception:
                    conf_val = 0.0
                st.markdown(f"**Confidence:** `{conf_val:.3f}`")

                probs = result.get("probs") or []
                # Coerce to floats & pad if needed
                try:
                    probs = [float(p) for p in probs]
                except Exception:
                    probs = []
                if len(probs) < 2:
                    probs = (probs + [0.0, 0.0])[:2]

                st.markdown(f"**Probabilities (Not Slang, Slang):** `{probs}`")

                p_slang = max(0.0, min(1.0, probs[1]))
                st.progress(p_slang)

                if p_slang > 0.8:
                    st.success("High slang probability ✅")
                elif p_slang > 0.5:
                    st.info("Moderate slang probability ⚠️")
                else:
                    st.warning("Low slang probability ❌")

# Footer
st.markdown("---")
st.caption("Developed by Adarsh Dubey — BERT+RoBERTa+Quantum Hybrid Model")
