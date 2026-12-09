import torch
import torch.nn as nn
import torch.nn.functional as F


class ProtoIDSEncoder(nn.Module):
    def __init__(self, input_dim, embedding_dim=32, dropout_rate=0.2):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.fc1 = nn.Linear(input_dim, 128)
        self.head128 = nn.Linear(128, embedding_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        embedding = self.head128(x)
        normalized_embedding = F.normalize(embedding, p=2, dim=1)
        return embedding, normalized_embedding
