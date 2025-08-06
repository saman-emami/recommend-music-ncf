import torch
import torch.nn as nn
from .config import Config
from typing import Sequence


class NCF(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = Config.embedding_dim,
        hidden_layers: Sequence[int] = Config.hidden_layers,
        dropout_rate: float = Config.dropout_rate,
    ):
        super(NCF, self).__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

        mlp_layers = []
        input_size = embedding_dim * 2  # Concatenation of user and item embeddings

        for hidden_size in hidden_layers:
            mlp_layers.append(nn.Linear(input_size, hidden_size))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(dropout_rate))
            input_size = hidden_size

        self.mlp = nn.Sequential(
            *mlp_layers,
            nn.Linear(hidden_layers[-1], 1),
            nn.Sigmoid(),
        )

    def forward(self, user, item):
        user_emb = self.user_embedding(user)
        item_emb = self.item_embedding(item)
        concat = torch.cat([user_emb, item_emb], dim=-1)
        return self.mlp(concat).squeeze()
