# load_and_predict.py
import torch
import numpy as np
from transformers import BertTokenizer, RobertaTokenizer
# If script.py is in the same dir, import the model class
from utils.predict_slang import predict_slang

import streamlit as st


def load_tokenizers(bert_dir="bert_tokenizer", roberta_dir="roberta_tokenizer"):
    # If you saved tokenizers to disk, load from there; otherwise use HF default names
    try:
        bert_tok = BertTokenizer.from_pretrained(bert_dir)
    except Exception:
        bert_tok = BertTokenizer.from_pretrained("bert-base-uncased")

    try:
        roberta_tok = RobertaTokenizer.from_pretrained(roberta_dir)
    except Exception:
        roberta_tok = RobertaTokenizer.from_pretrained("roberta-base")

    return bert_tok, roberta_tok

# --- helpers ---
def _strip_module_prefix(sd):
    if any(k.startswith("module.") for k in sd.keys()):
        return {k.replace("module.", "", 1): v for k, v in sd.items()}
    return sd

def _has_meta_params(model):
    return any(getattr(p, "is_meta", False) for p in model.parameters())

# --- robust loader ---
def load_model(weights_path="slang_model_weights.pth", device=None, n_qubits=6, n_layers=3):
    import torch
    from model.BertRobertaQuantumClassifier import BertRobertaQuantumClassifier

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Loading model on device:", device)

    # Instantiate the module (may be meta or real depending on your model code)
    model = BertRobertaQuantumClassifier(n_qubits=n_qubits, n_layers=n_layers)

    # If any param is meta, first materialize empty tensors on target device
    if _has_meta_params(model):
        # PyTorch ≥2.1
        model = model.to_empty(device=device)
    else:
        # Normal path: keep on CPU for cheaper load, move later
        model.to("cpu")

    # Load checkpoint to CPU
    ck = torch.load(weights_path, map_location="cpu")
    state = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    state = _strip_module_prefix(state)

    # Load weights (assign=True if available speeds up for to_empty case)
    try:
        missing, unexpected = model.load_state_dict(state, strict=True, assign=True)
    except TypeError:
        missing, unexpected = model.load_state_dict(state, strict=True), []

    if missing:
        print("Missing keys:", missing)
    if unexpected:
        print("Unexpected keys:", unexpected)

    # Ensure final device is correct (no-op if already to_empty'd on device)
    model.to(device)
    model.eval()
    return model, device
def batch_predict(texts, model, bert_tok, roberta_tok, device, batch_size=2):
    results = []
    for i in range(0, len(texts), batch_size):
        for text in texts[i:i+batch_size]:
            pred, conf, probs = predict_slang(model, bert_tok, roberta_tok, text, device)
            results.append({
                "text": text,
                "label": "Slang" if pred == 1 else "Not Slang",
                "confidence": float(conf),
                "probs": [float(p) for p in probs],
            })
    return results

@st.cache_resource(show_spinner=False)
def get_model_and_tokenizers(weights_path="weights/slang_model_weights.pth"):
    from transformers import BertTokenizer, RobertaTokenizer

    # Tokenizers
    try:
        bert_tok = BertTokenizer.from_pretrained("weights/bert_tokenizer")
    except Exception:
        bert_tok = BertTokenizer.from_pretrained("bert-base-uncased")

    try:
        roberta_tok = RobertaTokenizer.from_pretrained("weights/roberta_tokenizer")
    except Exception:
        roberta_tok = RobertaTokenizer.from_pretrained("roberta-base")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, device = load_model(weights_path, device=device, n_qubits=6, n_layers=3)
    return model, device, bert_tok, roberta_tok

def predict(text:str):
    

    model, device, bert_tok, roberta_tok = get_model_and_tokenizers()

    # 3) sample texts
    slangs = []
    slangs.append(text)
    texts = slangs

    # 4) run predictions
    pred, conf, probs = predict_slang(model, bert_tok, roberta_tok, text, device)

    # 5) print results
    result = {
        "text": text,
        "label": "Slang" if pred == 1 else "Not Slang",
        "confidence": float(conf),
        "probs": [float(p) for p in probs],  # [p_not_slang, p_slang]
    }
    return result

if __name__ == "__main__":
    samples = [
    "I am sooo happy!!! 😂 #yay",
    "This is the worst thing I've seen. Terrible.",
    "random qwerty blorg zzz"
    ]
    for s in samples:
        print("=== SAMPLE ===")
        predict(s)
        


