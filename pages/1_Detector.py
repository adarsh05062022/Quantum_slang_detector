# pages/1_Detector.py
import streamlit as st
from pathlib import Path
import numpy as np

st.set_page_config(page_title="Detector", layout="centered")

# Lightweight custom CSS for detector
st.markdown(
    """
    <style>
      .detector-card {
        background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
        border-radius: 12px;
        padding: 20px;
      }
      .slang-token {
        background: rgba(255,69,96,0.12);
        border-radius: 6px;
        padding: 2px 6px;
        margin: 2px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🔍 Slang Detector")
st.write("Type a sentence and the model will predict whether it contains slang. Shows probability, confidence gauge, and token highlights.")

# Input form
with st.form("detector_form"):
    text = st.text_area("Enter text to analyze", height=140, placeholder="e.g. lol bro that was lit")
    # show_explanations = st.checkbox("Show explainability (token highlights)", value=True)
    submitted = st.form_submit_button("🔎 Predict")

# Attempt to import your predict function; fallback to a dummy
def _dummy_predict(text: str):
    # returns dict: {text, label, confidence, probs}
    # simple heuristic: count slang tokens
    slang_words = {"lol", "brb", "lmao", "lit", "yeet", "bro", "fam", "sus"}
    toks = [t.strip(".,!?:;").lower() for t in text.split()]
    slang_count = sum(1 for t in toks if t in slang_words)
    p_slang = min(0.99, 0.15 + 0.45 * (slang_count))
    label = "slang" if p_slang > 0.5 else "not_slang"
    return {"text": text, "label": label, "confidence": float(p_slang), "probs": [1 - p_slang, p_slang]}

try:
    from predict import predict as model_predict  # user-provided predict function
except Exception:
    model_predict = None

if submitted:
    if not text or text.strip() == "":
        st.warning("Please enter some text before predicting.")
    else:
        with st.spinner("Analyzing..."):
            try:
                if model_predict:
                    result = model_predict(text)
                else:
                    result = _dummy_predict(text)
            except Exception as e:
                st.error("Prediction failed; using demo fallback.")
                st.exception(e)
                result = _dummy_predict(text)

        # Validate result
        if not isinstance(result, dict):
            st.error("Model returned unexpected result. Expected a dict.")
        else:
            label = result.get("label", "unknown")
            probs = result.get("probs", [0.0, 0.0])
            try:
                probs = [float(p) for p in probs]
            except Exception:
                probs = [0.0, 0.0]
            p_slang = float(probs[1]) if len(probs) > 1 else float(result.get("confidence", 0.0))

            # Layout for results
            left, right = st.columns([2, 1])
            with left:
                st.subheader("Result")
                st.markdown(f"**Prediction:** `{label}`")
                st.markdown(f"**Confidence:** `{result.get('confidence', 0.0):.3f}`")
                st.markdown("**Probabilities (Not Slang, Slang):** `{}`".format([round(p, 4) for p in probs]))

                # Pretty probability bar
                st.progress(p_slang)

                # Message
                if p_slang > 0.8:
                    st.success("High slang probability ✅")
                elif p_slang > 0.5:
                    st.info("Moderate slang probability ⚠️")
                else:
                    st.warning("Low slang probability ❌")

                # # Rewriting feature (optional)
                # if st.button("🔁 Suggest Formal Rewriting"):
                #     # naive rewriting: replace slang words (demo)
                #     replacements = {
                #         "lol": "haha",
                #         "brb": "be right back",
                #         "lmao": "that was very funny",
                #         "lit": "exciting",
                #         "yeet": "throw",
                #         "bro": "friend",
                #         "fam": "family",
                #         "sus": "suspicious"
                #     }
                #     words = text.split()
                #     rewritten = " ".join(replacements.get(w.lower().strip(".,!?;:"), w) for w in words)
                #     st.markdown("**Rewritten (formalized):**")
                #     st.write(rewritten)

            with right:
                st.subheader("Gauge")
                st.metric("Slang Probability", f"{p_slang*100:.1f}%")
                # Display small contextual tips
                st.markdown("<div class='muted'>Tip: Highlighted tokens show which parts of the sentence contributed most.</div>", unsafe_allow_html=True)

            st.markdown("---")

            # if show_explanations:
            #     st.subheader("Token-level explanation (demo)")
            #     # Very simple highlight: mark slang tokens in red-ish pill style
            #     toks = text.split()
            #     highlighted = []
            #     slang_set = {"lol", "brb", "lmao", "lit", "yeet", "bro", "fam", "sus", "wtf", "omg"}
            #     for tok in toks:
            #         clean = tok.strip(".,!?:;").lower()
            #         if clean in slang_set:
            #             highlighted.append(f"<span class='slang-token'>{tok}</span>")
            #         else:
            #             highlighted.append(tok)
            #     st.markdown(" ".join(highlighted), unsafe_allow_html=True)

