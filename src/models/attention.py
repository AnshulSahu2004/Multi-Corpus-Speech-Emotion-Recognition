"""
Additive Temporal Attention Mechanism.

Implements Bahdanau-style additive temporal attention over sequence encoder representations:
    e_t = v^T tanh(W h_t + b)
    alpha_t = softmax(e_t)
    c = sum_t (alpha_t * h_t)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdditiveTemporalAttention(nn.Module):
    def __init__(self, hidden_dim: int, attention_dim: int = 128):
        super().__init__()
        self.w_proj = nn.Linear(hidden_dim, attention_dim, bias=True)
        self.v_proj = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h: Tensor of shape (batch_size, seq_len, hidden_dim)
        Returns:
            context: Tensor of shape (batch_size, hidden_dim)
            weights: Tensor of shape (batch_size, seq_len)
        """
        # (batch_size, seq_len, attention_dim)
        score = torch.tanh(self.w_proj(h))
        # (batch_size, seq_len, 1) -> (batch_size, seq_len)
        scores = self.v_proj(score).squeeze(-1)
        weights = F.softmax(scores, dim=-1)
        # (batch_size, 1, seq_len) @ (batch_size, seq_len, hidden_dim) -> (batch_size, 1, hidden_dim)
        context = torch.bmm(weights.unsqueeze(1), h).squeeze(1)
        return context, weights
