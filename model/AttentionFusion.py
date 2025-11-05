import torch
import torch.nn as nn

class AttentionFusion(nn.Module):
    """Attention-based fusion layer for combining BERT and RoBERTa outputs"""

    def __init__(self, hidden_size: int = 768):
        super().__init__()
        self.hidden_size = hidden_size

        # Attention weights for fusion
        self.bert_attention = nn.Linear(hidden_size, 1)
        self.roberta_attention = nn.Linear(hidden_size, 1)

        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_size * 2)

    def forward(self, bert_output, roberta_output):
        # Calculate attention weights
        bert_weight = torch.sigmoid(self.bert_attention(bert_output))
        roberta_weight = torch.sigmoid(self.roberta_attention(roberta_output))

        # Normalize weights
        total_weight = bert_weight + roberta_weight
        bert_weight = bert_weight / total_weight
        roberta_weight = roberta_weight / total_weight

        # Apply attention weights
        weighted_bert = bert_weight * bert_output
        weighted_roberta = roberta_weight * roberta_output

        # Concatenate and normalize
        fused_output = torch.cat([weighted_bert, weighted_roberta], dim=1)
        fused_output = self.layer_norm(fused_output)

        return fused_output
