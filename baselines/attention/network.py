"""Question-event adaptations of the MIT-licensed pyKT AKT and FoLiBiKT implementations."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.h = heads
        self.d_k = width // heads
        self.v_linear = nn.Linear(width, width)
        self.k_linear = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(width, width)
        self.gammas = nn.Parameter(torch.empty(heads, 1, 1))
        nn.init.xavier_uniform_(self.gammas)
        for projection in (self.k_linear, self.v_linear):
            nn.init.xavier_uniform_(projection.weight)
            nn.init.zeros_(projection.bias)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, query, values, allowed, distance, bias, strict, author_folibi=False):
        batch, width, dim = query.shape
        # Every configured layer uses the same key/query input and projection.
        key = self.k_linear(query).reshape(batch, width, self.h, self.d_k).transpose(1, 2)
        value = self.v_linear(values).reshape(batch, width, self.h, self.d_k).transpose(1, 2)
        scores = (key @ key.transpose(-2, -1)) / math.sqrt(self.d_k)
        if bias is not None:
            scores = scores + bias
        if author_folibi and strict:
            # Im et al. use additive positional bias alone in the retriever.
            weights = scores.masked_fill(~allowed, -1e32).softmax(-1)
        else:
            with torch.no_grad():
                initial = scores.masked_fill(~allowed, -1e32).softmax(-1) * allowed
                remaining = initial.sum(-1, keepdim=True) - initial.cumsum(-1)
                context_distance = (remaining * distance).clamp_min(0).sqrt()
            decay = (-F.softplus(self.gammas) * context_distance).exp().clamp(1e-5, 1e5)
            adjusted = scores * decay
            if author_folibi:
                # Their two encoder attention scores are computed inside no_grad.
                adjusted = adjusted.detach()
            weights = adjusted.masked_fill(~allowed, -1e32).softmax(-1)
        if strict:
            weights = torch.cat((torch.zeros_like(weights[:, :, :1]), weights[:, :, 1:]), dim=2)
        result = self.dropout(weights) @ value
        return self.out_proj(result.transpose(1, 2).reshape(batch, width, dim))


class Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim, inner, dropout = config["d_model"], config["d_ff"], config["dropout"]
        self.author_folibi = config["emb_type"] == "author_folibi"
        self.masked_attn_head = Attention(dim, config["num_attn_heads"], dropout)
        self.layer_norm1 = nn.LayerNorm(dim)
        self.dropout1 = nn.Dropout(dropout)
        self.linear1 = nn.Linear(dim, inner)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(inner, dim)
        self.layer_norm2 = nn.LayerNorm(dim)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, values, allowed, distance, bias, strict=False, feedforward=True):
        attended = self.masked_attn_head(x, values, allowed, distance, bias, strict, self.author_folibi)
        x = self.layer_norm1(x + self.dropout1(attended))
        if feedforward:
            hidden = self.linear2(self.dropout(F.relu(self.linear1(x))))
            x = self.layer_norm2(x + self.dropout2(hidden))
        return x


class Architecture(nn.Module):
    def __init__(self, cfg, maxlen):
        super().__init__()
        self.blocks_1 = nn.ModuleList(Layer(cfg) for _ in range(cfg["n_blocks"]))
        self.blocks_2 = nn.ModuleList(Layer(cfg) for _ in range(2 * cfg["n_blocks"]))
        pos = torch.arange(maxlen)
        relative = pos[:, None] - pos
        self.register_buffer("past", relative > 0, persistent=False)
        self.register_buffer("current", relative >= 0, persistent=False)
        self.register_buffer("distance", relative.abs().float(), persistent=False)
        bias = None
        self.author_folibi = cfg["emb_type"] == "author_folibi"
        if self.author_folibi or cfg["emb_type"] == "qid_alibi":
            heads = cfg["num_attn_heads"]
            if heads & (heads - 1):
                raise ValueError("Published settings use powers of two for the head count")
            slopes = 2 ** (-8 * torch.arange(1, heads+1, dtype=torch.float32) / heads)
            bias = -slopes[:, None, None] * self.distance
        self.register_buffer("bias", bias, persistent=False)

    def forward(self, x, y):
        length = x.size(1)
        current = self.current[:length, :length]
        past = self.past[:length, :length]
        distance = self.distance[:length, :length]
        bias = None if self.bias is None else self.bias[:, :length, :length]
        encoder_bias = None if self.author_folibi else bias
        for layer in self.blocks_1:
            y = layer(y, y, current, distance, encoder_bias)
        for index in range(0, len(self.blocks_2), 2):
            x = self.blocks_2[index](x, x, current, distance, encoder_bias, feedforward=False)
            x = self.blocks_2[index+1](x, y, past, distance, bias, strict=True)
        return x


class QuestionAKT(nn.Module):
    def __init__(self, cfg, meta, l2=1e-5):
        super().__init__()
        dim = cfg["d_model"]
        concepts = meta["n_concepts"]
        self.l2 = l2
        self.author_folibi = cfg["emb_type"] == "author_folibi"
        self.one_based = self.author_folibi or cfg["emb_type"] == "author_akt"
        pad = 0 if self.author_folibi else None
        self.difficult_param = nn.Embedding(meta["n_questions"] + 1, 1, padding_idx=pad)
        self.q_embed_diff = nn.Embedding(concepts + 1, dim, padding_idx=pad)
        self.qa_embed_diff = nn.Embedding(2 * concepts + (2 if self.author_folibi else 1), dim, padding_idx=pad)
        self.q_embed = nn.Embedding(concepts + int(self.one_based), dim, padding_idx=pad)
        self.qa_embed = nn.Embedding(3 if self.author_folibi else 2, dim, padding_idx=pad)
        self.model = Architecture(cfg, meta["max_length"])
        self.out = nn.Sequential(nn.Linear(2*dim, 512), nn.ReLU(), nn.Dropout(cfg["dropout"]),
                                 nn.Linear(512, 256), nn.ReLU(), nn.Dropout(cfg["dropout"]), nn.Linear(256, 1))
        if not self.author_folibi:
            nn.init.zeros_(self.difficult_param.weight)

    def forward(self, q, c, y):
        # Prepared q is one-based (zero is padding). c is zero-based with -1 padding.
        present = (c >= 0).unsqueeze(-1)
        kc = (c + int(self.one_based)).clamp_min(0)
        count = present.sum(-2).clamp_min(1)
        base = (self.q_embed(kc) * present).sum(-2) / count
        variation = (self.q_embed_diff(kc) * present).sum(-2) / count
        difficulty = self.difficult_param(q)
        question = base + difficulty * variation
        interaction = self.qa_embed(y) + base + difficulty * (self.qa_embed_diff(y) + variation)
        hidden = self.model(question, interaction)
        logits = self.out(torch.cat((hidden, question), dim=-1)).squeeze(-1)
        reg = (difficulty.squeeze(-1).square() * (q > 0)).sum() * self.l2
        return logits, reg
