"""Channel-independent patch transformer forecaster (PatchTST-style).

Exposes attention maps of the final encoder layer so that the CAB-B
bootstrap can compute attention-entropy difficulty scores without a
second forward pass.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    """Reversible instance normalization (Kim et al., ICLR 2022)."""

    def __init__(self, num_channels: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.gamma = nn.Parameter(torch.ones(num_channels))
            self.beta = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        # x: (batch, length, channels)
        if mode == "norm":
            self._mean = x.mean(dim=1, keepdim=True).detach()
            self._std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
            x = (x - self._mean) / self._std
            if self.affine:
                x = x * self.gamma + self.beta
            return x
        if mode == "denorm":
            if self.affine:
                x = (x - self.beta) / (self.gamma + self.eps)
            return x * self._std + self._mean
        raise ValueError(f"unknown mode {mode!r}")


class MultiHeadAttention(nn.Module):
    """Standard scaled dot-product MHA that returns attention weights."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, N, d_model)
        bsz, n, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def split(t):
            return t.view(bsz, n, self.n_heads, self.d_k).transpose(1, 2)

        q, k, v = split(q), split(k), split(v)  # (B, M, N, d_k)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)
        attn = F.softmax(scores, dim=-1)  # (B, M, N, N)
        out = self.dropout(attn) @ v
        out = out.transpose(1, 2).reshape(bsz, n, -1)
        return self.proj(out), attn


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, attn = self.attn(self.norm1(x))
        x = x + self.dropout(h)
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x, attn


class PatchTransformer(nn.Module):
    """Channel-independent patch transformer for multivariate forecasting.

    Input  : (batch, lookback, channels)
    Output : (batch, horizon, channels), plus final-layer attention maps
             (batch * channels, heads, patches, patches) if requested.
    """

    def __init__(
        self,
        lookback: int,
        horizon: int,
        n_channels: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 128,
        n_heads: int = 16,
        n_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.2,
        use_revin: bool = True,
    ):
        super().__init__()
        self.lookback, self.horizon, self.n_channels = lookback, horizon, n_channels
        self.patch_len, self.stride = patch_len, stride
        self.n_patches = (lookback - patch_len) // stride + 2  # +1 padded patch

        self.revin = RevIN(n_channels) if use_revin else None
        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(self.n_patches, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        )
        self.head = nn.Linear(self.n_patches * d_model, horizon)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C) -> (B*C, n_patches, patch_len)
        bsz = x.shape[0]
        x = x.permute(0, 2, 1)  # (B, C, L)
        pad = x[:, :, -1:].repeat(1, 1, self.stride)
        x = torch.cat([x, pad], dim=-1)
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        return patches.reshape(bsz * self.n_channels, self.n_patches, self.patch_len)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz = x.shape[0]
        if self.revin is not None:
            x = self.revin(x, "norm")
        z = self.dropout(self.embed(self._patchify(x)) + self.pos)
        attn_last = None
        for layer in self.layers:
            z, attn_last = layer(z)
        out = self.head(z.reshape(z.shape[0], -1))  # (B*C, H)
        out = out.view(bsz, self.n_channels, self.horizon).permute(0, 2, 1)
        if self.revin is not None:
            out = self.revin(out, "denorm")
        if return_attention:
            return out, attn_last  # attn: (B*C, heads, N, N)
        return out

    @staticmethod
    def attention_entropy(attn: torch.Tensor, n_channels: int) -> torch.Tensor:
        """Normalized attention entropy score per batch element.

        attn: (B*C, M, N, N) final-layer attention. Returns (B,) scores in [0, 1].
        """
        eps = 1e-12
        n = attn.shape[-1]
        ent = -(attn * (attn + eps).log()).sum(dim=-1) / math.log(n)  # (B*C, M, N)
        per_series = ent.mean(dim=(1, 2))  # (B*C,)
        return per_series.view(-1, n_channels).mean(dim=1)  # (B,)
