import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, RobertaTokenizer, RobertaModel, AutoTokenizer
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

from .AttentionFusion import AttentionFusion
from .QuantumLayer import QuantumLayer

class BertRobertaQuantumClassifier(nn.Module):
    """Enhanced Hybrid BERT+RoBERTa+Quantum classifier"""

    def __init__(self, bert_model_name: str = 'bert-base-uncased',
                 roberta_model_name: str = 'roberta-base',
                 n_qubits: int = 6, n_layers: int = 3, dropout_rate: float = 0.3):
        super().__init__()

        # BERT encoder
        self.bert = BertModel.from_pretrained(bert_model_name)

        # RoBERTa encoder
        self.roberta = RobertaModel.from_pretrained(roberta_model_name)

        # Freeze most parameters for faster training
        for param in self.bert.parameters():
            param.requires_grad = False
        for param in self.roberta.parameters():
            param.requires_grad = False

        # Unfreeze last few layers for fine-tuning
        for param in self.bert.encoder.layer[-2:].parameters():
            param.requires_grad = True
        for param in self.roberta.encoder.layer[-2:].parameters():
            param.requires_grad = True

        # Attention-based fusion layer
        self.fusion_layer = AttentionFusion(hidden_size=768)

        # Quantum layer
        self.quantum_layer = QuantumLayer(n_qubits, n_layers)

        # Enhanced classification head
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Sequential(
            nn.Linear(n_qubits, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(dropout_rate),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(16, 2)  # Binary classification
        )

    def mean_pool(self,hidden_states, attention_mask):
        mask = attention_mask.unsqueeze(-1).float()        # (B, L, 1)
        summed = (hidden_states * mask).sum(dim=1)         # (B, H)
        counts = mask.sum(dim=1).clamp(min=1e-9)           # (B, 1)
        return summed / counts                             # (B, H)

    def forward(self, bert_input_ids, bert_attention_mask, roberta_input_ids, roberta_attention_mask):
        # BERT encoding
        bert_output = self.bert(input_ids=bert_input_ids, attention_mask=bert_attention_mask)
        bert_pooled = self.mean_pool(bert_output.last_hidden_state, bert_attention_mask)

        # RoBERTa encoding
        roberta_output = self.roberta(input_ids=roberta_input_ids, attention_mask=roberta_attention_mask)
        roberta_pooled = self.mean_pool(roberta_output.last_hidden_state, roberta_attention_mask)

        # Apply dropout to individual outputs
        bert_pooled = self.dropout(bert_pooled)
        roberta_pooled = self.dropout(roberta_pooled)

        # Fuse BERT and RoBERTa outputs using attention
        fused_output = self.fusion_layer(bert_pooled, roberta_pooled)

        # Quantum processing
        quantum_output = self.quantum_layer(fused_output)

        # Final classification
        logits = self.classifier(quantum_output)

        return logits
