"""Masked attention actor-critic with problem-specific parameters.

No positional encoding is desired: reordering equivalent candidate tokens
should reorder their action probabilities, not change the decision.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.distributions import Categorical
from .envs import FEATURES


class AttentionActorCritic(nn.Module):
    def __init__(self, width=128, heads=4, layers=3):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(FEATURES, width), nn.LayerNorm(width), nn.GELU())
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, heads, width * 4, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True),
            layers, enable_nested_tensor=False,
        )
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        self.logit_scale = width ** -0.5

    def forward(self, tokens, mask):
        if tokens.ndim != 3 or mask.shape != tokens.shape[:2] or not mask.any(dim=-1).all():
            raise ValueError("expected [batch, actions, features] and at least one legal action per row")
        h = self.encoder(self.embed(tokens))
        context = h.mean(dim=1)
        logits = torch.einsum("bd,bnd->bn", self.query(context), self.key(h)) * self.logit_scale
        logits = 10.0 * torch.tanh(logits)
        logits = logits.masked_fill(~mask, -torch.inf)
        return Categorical(logits=logits), self.value(context).squeeze(-1)
