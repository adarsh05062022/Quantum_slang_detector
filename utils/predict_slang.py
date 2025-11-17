import torch

from .prepare_data import prepare_data

def predict_slang(model, bert_tokenizer, roberta_tokenizer, text: str, device):
    
    text = prepare_data(text)
    """Predict if text contains slang using the enhanced model"""
    model.eval()

    # Tokenize input with both tokenizers
    bert_encoding = bert_tokenizer(
        text,
        truncation=True,
        padding='max_length',
        max_length=128,
        return_tensors='pt'
    )

    roberta_encoding = roberta_tokenizer(
        text,
        truncation=True,
        padding='max_length',
        max_length=128,
        return_tensors='pt'
    )

    bert_input_ids = bert_encoding['input_ids'].to(device)
    bert_attention_mask = bert_encoding['attention_mask'].to(device)
    roberta_input_ids = roberta_encoding['input_ids'].to(device)
    roberta_attention_mask = roberta_encoding['attention_mask'].to(device)

    with torch.no_grad():
        logits = model(bert_input_ids, bert_attention_mask,
                      roberta_input_ids, roberta_attention_mask)
        probabilities = torch.softmax(logits, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()

    return predicted_class, confidence, probabilities[0].cpu().numpy()
