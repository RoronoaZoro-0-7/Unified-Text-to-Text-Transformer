from __future__ import annotations

import math

import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = d_model // heads

        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, target_length, channels = q.shape

        q_proj = self.q(q).view(batch_size, target_length, self.heads, self.head_dim).transpose(1, 2)
        k_proj = self.k(k).view(batch_size, -1, self.heads, self.head_dim).transpose(1, 2)
        v_proj = self.v(v).view(batch_size, -1, self.heads, self.head_dim).transpose(1, 2)

        scores = (q_proj @ k_proj.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attention = torch.softmax(scores, dim=-1)
        out = attention @ v_proj
        out = out.transpose(1, 2).contiguous().view(batch_size, target_length, channels)
        return self.out(out)


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, heads: int) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(d_model, heads)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), self.ln1(x), self.ln1(x), mask)
        x = x + self.ff(self.ln2(x))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, heads: int) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, heads)
        self.cross_attn = MultiHeadAttention(d_model, heads)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        enc_out: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.ln1(x), self.ln1(x), self.ln1(x), tgt_mask)
        x = x + self.cross_attn(self.ln2(x), enc_out, enc_out, src_mask)
        x = x + self.ff(self.ln3(x))
        return x


class Transformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, heads: int = 4, layers: int = 3) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.encoder = nn.ModuleList([EncoderBlock(d_model, heads) for _ in range(layers)])
        self.decoder = nn.ModuleList([DecoderBlock(d_model, heads) for _ in range(layers)])
        self.fc = nn.Linear(d_model, vocab_size)

    def make_src_mask(self, mask: torch.Tensor) -> torch.Tensor:
        return mask.unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        _, seq_len = tgt.shape
        mask = torch.tril(torch.ones(seq_len, seq_len, device=tgt.device))
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        src_emb = self.embed(src)
        tgt_emb = self.embed(tgt)
        src_mask = self.make_src_mask(src_mask)

        enc_out = src_emb
        for layer in self.encoder:
            enc_out = layer(enc_out, src_mask)

        tgt_mask = self.make_tgt_mask(tgt)
        out = tgt_emb
        for layer in self.decoder:
            out = layer(out, enc_out, src_mask, tgt_mask)

        return self.fc(out)
