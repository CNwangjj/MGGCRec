"""Standard LightGCN baseline.

Reference:
    He et al., "LightGCN: Simplifying and Powering Graph Convolution Network
    for Recommendation", SIGIR 2020.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LightGCN(nn.Module):
    """LightGCN with symmetric-normalized propagation and mean layer pooling."""

    def __init__(self, num_users, num_items, embedding_dim=64, num_layers=2):
        super().__init__()
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.num_nodes = self.num_users + self.num_items
        self.num_layers = int(num_layers)
        self.user_embedding = nn.Embedding(self.num_users, embedding_dim)
        self.item_embedding = nn.Embedding(self.num_items, embedding_dim)
        nn.init.normal_(self.user_embedding.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.1)

    def encode(self, norm_adj):
        """Return final node representations: mean of E0, E1, ..., EL."""
        e0 = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        layer_outputs = [e0]
        e = e0
        for _ in range(self.num_layers):
            e = torch.sparse.mm(norm_adj, e)
            layer_outputs.append(e)
        return torch.stack(layer_outputs, dim=0).mean(dim=0)

    def bpr_loss(self, norm_adj, users, pos_items, neg_items):
        """Standard BPR loss and batch L2 regularization term."""
        emb = self.encode(norm_adj)
        u = emb[users]
        pos = emb[self.num_users + pos_items]
        neg = emb[self.num_users + neg_items]
        pos_scores = (u * pos).sum(dim=-1)
        neg_scores = (u * neg).sum(dim=-1)
        bpr = F.softplus(neg_scores - pos_scores).mean()

        batch = float(max(1, users.numel()))
        reg = 0.5 * (
            self.user_embedding(users).pow(2).sum()
            + self.item_embedding(pos_items).pow(2).sum()
            + self.item_embedding(neg_items).pow(2).sum()
        ) / batch
        return bpr, reg

    @torch.no_grad()
    def full_sort_scores(self, norm_adj, users):
        """Scores of the given users against all items."""
        emb = self.encode(norm_adj)
        return emb[users] @ emb[self.num_users:].t()
