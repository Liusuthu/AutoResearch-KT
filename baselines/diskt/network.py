"""DisKT adapted from zyy-2001/DisKT, commit 89b742243cc03dbd33ebeaf724ba3b9a04edbd28.

Copyright (c) 2025 yiyunzhou. MIT license, see LICENSE.DisKT.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.v_linear = nn.Linear(width, width)
        self.k_linear = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)
        self.dropout = dropout
        for projection in (self.k_linear, self.v_linear):
            nn.init.xavier_uniform_(projection.weight)
            nn.init.zeros_(projection.bias)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, interactions):
        batch, length, width = x.shape
        # The configured architecture ties key and query weights.
        k = self.k_linear(x).reshape(batch, length, self.heads, -1).transpose(1, 2)
        v = self.v_linear(interactions).reshape(batch, length, self.heads, -1).transpose(1, 2)
        h = F.scaled_dot_product_attention(
            k[:, :, 1:], k[:, :, :-1], v[:, :, :-1], is_causal=True,
            dropout_p=self.dropout if self.training else 0.0)
        h = F.pad(h, (0, 0, 1, 0)).transpose(1, 2).reshape(batch, length, width)
        return self.out_proj(h)


class TransformerLayer(nn.Module):
    def __init__(self, width, heads, dropout, d_ff):
        super().__init__()
        self.masked_attn_head = MultiHeadAttention(width, heads, dropout)
        self.layer_norm1 = nn.LayerNorm(width)
        self.dropout1 = nn.Dropout(dropout)
        self.linear1 = nn.Linear(width, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, width)
        self.layer_norm2 = nn.LayerNorm(width)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, interactions):
        x = self.layer_norm1(x + self.dropout1(self.masked_attn_head(x, interactions)))
        delta = self.linear2(self.dropout(F.relu(self.linear1(x))))
        return self.layer_norm2(x + self.dropout2(delta))


class CosinePositionalEmbedding(nn.Module):
    def __init__(self, width, seq_len):
        super().__init__()
        positions = torch.arange(seq_len)[:, None]
        angles = positions * torch.exp(torch.arange(0, width, 2) * (-math.log(10000.) / width))
        # Preserve upstream initialization's RNG consumption.
        pe = torch.randn(seq_len, width)
        pe[:, 0::2], pe[:, 1::2] = angles.sin(), angles.cos()
        self.weight = nn.Parameter(pe.unsqueeze(0), requires_grad=False)


class Architecture(nn.Module):
    def __init__(self, width, heads, dropout, d_ff, blocks, seq_len):
        super().__init__()
        self.blocks_2 = nn.ModuleList(
            TransformerLayer(width, heads, dropout, d_ff) for _ in range(blocks))
        self.position_emb = CosinePositionalEmbedding(width, seq_len)

    def forward(self, question, interaction):
        position = self.position_emb.weight[:, :question.shape[1]]
        x, y = question + position, interaction + position
        for block in self.blocks_2:
            x = block(x, y)
        return x


class FeedForward(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.w_1 = nn.Linear(width, 2 * width)
        self.w_2 = nn.Linear(2 * width, width)
        self.dropout = nn.Dropout(dropout)
        self.LayerNorm = nn.LayerNorm(width, eps=1e-12)

    def forward(self, x):
        y = self.w_2(self.dropout(F.gelu(self.w_1(x))))
        return self.LayerNorm(x + self.dropout(y))


class DualAttention(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.heads = heads
        self.dropout = nn.Dropout(0.1)  # Upstream default is independent of model dropout.

    def forward(self, x, pos, neg, contradiction):
        batch, length, width = x.shape
        keys, pos, neg = [v.reshape(batch, length, self.heads, -1).transpose(1, 2)
                          for v in (x, pos, neg)]
        scores = (keys @ keys.transpose(-2, -1)) / math.sqrt(width // self.heads)
        future = torch.ones(length, length, dtype=torch.bool, device=x.device).triu()
        weights = F.softmax(scores.masked_fill(future, -1e32), dim=-1)
        weights = weights.masked_fill(contradiction[:, None, None, :], 0)
        # The corrected upstream implementation re-applies causality before its second softmax.
        weights = F.softmax(weights.masked_fill(future, -1e32), dim=-1)
        weights = self.dropout(F.pad(weights[:, :, 1:], (0, 0, 1, 0)))
        return [(weights @ v).transpose(1, 2).reshape(batch, length, width) for v in (pos, neg)]


class DisKT(nn.Module):
    def __init__(self, num_skills, num_questions, seq_len, embedding_size, num_blocks,
                 dropout, num_attn_heads, d_ff, final_fc_dim, final_fc_dim2):
        super().__init__()
        d = embedding_size
        self.difficult_param = nn.Embedding(num_questions + 1, d)
        self.q_embed_diff = nn.Embedding(num_skills + 1, d)
        self.qa_embed_diff = nn.Embedding(2 * num_skills + 1, d)
        self.q_embed = nn.Embedding(num_skills, d)
        self.qa_embed = nn.Embedding(3, d)
        self.model = Architecture(d, num_attn_heads, dropout, d_ff, num_blocks, seq_len)
        self.ffn = FeedForward(d, dropout)
        self.dual_attention = DualAttention(num_attn_heads)
        self.out = nn.Sequential(nn.Linear(3*d, final_fc_dim), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(final_fc_dim, final_fc_dim2), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(final_fc_dim2, 1))
        nn.init.zeros_(self.difficult_param.weight)

    def rasch_emb(self, skill, question, response):
        base, difficulty = self.q_embed(skill), self.difficult_param(question)
        x = base + difficulty * self.q_embed_diff(skill)
        y = base + self.qa_embed(response) + difficulty * self.qa_embed_diff(response)
        return x, y, difficulty

    def forward(self, question, skill, label, contradiction):
        response = label.clamp_min(0)
        _, pos, _ = self.rasch_emb(response * skill, response * question, 2 - response)
        _, neg, _ = self.rasch_emb((1-response) * skill, (1-response) * question, 2 * response)
        q, qa, difficulty = self.rasch_emb(skill, question, response)
        distance = None
        if self.training:
            # The original regularizer includes padding; compute the same L2 distance
            # over actual sequence events so the loss is invariant to padded width.
            diff = (pos - neg + 1e-6) * (label >= 0).unsqueeze(-1)
            distance = torch.linalg.vector_norm(diff.flatten(1), dim=1)
        x = self.model(q, qa)
        pos, neg = self.dual_attention(x, self.ffn(pos), self.ffn(neg), contradiction)
        h = torch.cat([x - (pos + neg) - difficulty, q, pos - neg], dim=-1)
        return self.out(h).squeeze(-1)[:, 1:].float(), distance
