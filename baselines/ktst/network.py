"""KTST(mean), adapted from the authors' MIT-licensed model. See LICENSE.ktst."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class CausalAttention(nn.Module):
    """Tied key/query projection with a positive learned ALiBi slope per head."""
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.in_proj_weight = nn.Parameter(torch.empty(3 * width, width))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * width))
        self.out_proj = nn.Linear(width, width)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)
        # These ASSIST09 configs all use power-of-two head counts.
        assert heads in (4, 8)
        slopes = torch.tensor([2.0 ** (-8.0 * (i + 1) / heads) for i in range(heads)])
        self.attn_variant = nn.Module()
        self.attn_variant.thetas = nn.Parameter((slopes + torch.log(-torch.expm1(-slopes))).reshape(heads, 1, 1))

    def forward(self, query, value):
        batch, length, width = query.shape
        dim = width // self.heads
        _, wk, wv = self.in_proj_weight.chunk(3)
        _, bk, bv = self.in_proj_bias.chunk(3)
        def split(x):
            return x.reshape(batch, length, self.heads, dim).transpose(1, 2)
        q = split(F.linear(query, wk, bk))
        v = split(F.linear(value, wv, bv))
        slope = F.softplus(self.attn_variant.thetas)
        pos = torch.arange(length, device=q.device, dtype=q.dtype)
        dropout = self.dropout if self.training else 0.0
        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
            # softmax_j(s_ij + slope*(j-i)) = softmax_j(s_ij + slope*j).
            # One extra dot-product coordinate lets Flash SDPA evaluate both terms.
            # Round head width to a multiple of eight, with other coordinates zero.
            slope_coord = (slope * math.sqrt(dim)).to(q.dtype).expand(batch, -1, length, 1)
            pos_coord = pos.view(1, 1, length, 1).expand(batch, self.heads, -1, 1)
            q1 = F.pad(torch.cat((q, slope_coord), -1), (0, 7))
            k1 = F.pad(torch.cat((q, pos_coord), -1), (0, 7))
            v1 = F.pad(v, (0, 8))
            out = F.scaled_dot_product_attention(q1, k1, v1, is_causal=True, dropout_p=dropout, scale=dim**-0.5)[..., :dim]
        else:
            distance = pos[None, :] - pos[:, None]
            bias = (slope * distance).masked_fill(distance > 0, -torch.inf)
            out = F.scaled_dot_product_attention(q, q, v, attn_mask=bias, dropout_p=dropout)
        return self.out_proj(out.transpose(1, 2).reshape(batch, length, width))


class Layer(nn.Module):
    def __init__(self, width, heads, hidden, dropout, decoder):
        super().__init__()
        self.self_attn = CausalAttention(width, heads, dropout)
        if decoder:
            self.cross_attn = CausalAttention(width, heads, dropout)
        self.linear1 = nn.Linear(width, hidden)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(hidden, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        if decoder:
            self.norm3 = nn.LayerNorm(width)

    def forward(self, x, memory=None):
        x = self.norm1(x + self.dropout(self.self_attn(x, x)))
        if memory is not None:
            x = self.norm2(x + self.dropout(self.cross_attn(x, memory)))
        ff = self.linear2(self.dropout(F.relu(self.linear1(x))))
        return (self.norm2 if memory is None else self.norm3)(x + self.dropout(ff))


class KTST(nn.Module):
    def __init__(self, meta, cfg):
        super().__init__()
        assert (cfg['aggregation'], cfg['attn_variant']) == ('q_mean_c', 'learnable_alibi_monotonic_q_k')
        assert cfg['use_zero_init'] and cfg['use_bias_emb'] and not cfg['use_decoder_only']
        d, drop = cfg['d_model'], cfg['dropout']
        self.q_emb = nn.Embedding(meta['n_questions'] + 1, d)
        self.c_emb = nn.Embedding(meta['n_concepts'] + 1, d)
        self.r_emb = nn.Embedding(3, d)
        self.b_emb = nn.Embedding(1, d)
        self.model = nn.Module()
        for name in ('encoder', 'decoder'):
            stack = nn.Module()
            stack.layers = nn.ModuleList(
                Layer(d, cfg['nhead_tf'], cfg['dim_feedforward'], drop, name == 'decoder')
                for _ in range(cfg['num_layers_tf_' + name[:3]])
            )
            setattr(self.model, name, stack)
        self.clf = nn.Sequential(nn.Linear(2 * d, cfg['dim_classifier']), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(cfg['dim_classifier'], 256), nn.ReLU(), nn.Dropout(drop), nn.Linear(256, 1))
        nn.init.zeros_(self.q_emb.weight)

    def forward(self, q, c, y):
        tagged = c != 0
        skills = (self.c_emb(c) * tagged.unsqueeze(-1)).sum(dim=2) / tagged.sum(dim=2, keepdim=True).clamp_min(1)
        x = self.q_emb(q) + skills
        memory = (x + self.r_emb(y + 1)) + self.b_emb.weight[0]
        x = x + self.b_emb.weight[0]
        for layer in self.model.encoder.layers:
            memory = layer(memory)
        memory = torch.cat((torch.full_like(memory[:, :1], -1), memory[:, :-1]), dim=1)
        tgt = x
        for layer in self.model.decoder.layers:
            tgt = layer(tgt, memory)
        return self.clf(torch.cat((tgt, x), dim=-1)).squeeze(-1)
