#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build0 (from scratch) - Micro-GPT ditulis dari nol dengan NumPy.

Arsitektur (GPT-style, bobot awal acak, TANPA pre-trained):
    Token Embedding + Positional Embedding
    x4 [ LayerNorm -> Multi-Head Causal Self-Attention -> residual
         LayerNorm -> Feed-Forward (GELU) -> residual ]
    LayerNorm final -> Linear (weight-tied dengan embedding) -> logits

Default: d_model=192, n_heads=4, n_layers=4, block=256, ~1,9 juta parameter.

Dua backend:
  - NumPy (selalu tersedia di Termux via python-numpy): forward + backprop manual.
  - PyTorch CPU (opsional, kalau terpasang): autograd + AdamW, lebih cepat.
Keduanya memakai kamus bobot yang sama, jadi checkpoint bisa dipindah.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:  # PyTorch opsional; NumPy tetap bisa latih & jalankan model
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except Exception:  # pragma: no cover - tergantung environment
    torch, nn, F = None, None, None
    HAS_TORCH = False

_GELU_C = math.sqrt(2.0 / math.pi)


# [UPGRADE-FASE-1] Titik tuning parameter dasar kelahiran: ubah block_size,
#                  d_model, n_heads, atau n_layers di sini saat loss stagnan.
@dataclass
class GPTConfig:
    vocab_size: int = 512
    d_model: int = 192
    n_heads: int = 4
    n_layers: int = 4
    block_size: int = 256
    ff_mult: int = 4
    eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def num_params(self) -> int:
        D, T, L, Fm, V = self.d_model, self.block_size, self.n_layers, self.ff_mult, self.vocab_size
        per_layer = (
            4 * D
            + (3 * D * D + 3 * D)          # qkv
            + (D * D + D)                  # attention projection
            + 4 * D                        # ln2
            + (Fm * D * D + Fm * D)        # ffn up
            + (D * Fm * D + D)             # ffn down
        )
        return V * D + T * D + L * per_layer + 2 * D


# ------------------------------------------------------------------ util
def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted.astype(np.float32))
    return exp / np.sum(exp, axis=axis, keepdims=True)


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(_GELU_C * (x + 0.044715 * x ** 3)))


def gelu_grad(x: np.ndarray) -> np.ndarray:
    inner = _GELU_C * (x + 0.044715 * x ** 3)
    t = np.tanh(inner)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * _GELU_C * (1.0 + 3.0 * 0.044715 * x ** 2)


def layernorm_forward(x, w, b, eps):
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xn = (x - mu) * inv
    return xn * w + b, (xn, inv)


def layernorm_backward(dout, x, cache, w):
    xn, inv = cache  # (normalized value, 1/sqrt(var+eps)) dari forward
    dxn = dout * w
    dw = np.sum(dout * xn, axis=(0, 1))
    db = np.sum(dout, axis=(0, 1))
    dx = inv * (dxn - np.mean(dxn, axis=-1, keepdims=True)
                - xn * np.mean(dxn * xn, axis=-1, keepdims=True))
    return dx, dw, db


# [UPGRADE-FASE-4] Titik peningkatan arsitektur & kuantisasi: skala bobot ini
#                  untuk d_model/n_layers lebih besar, atau ekspor ke Torch lalu
#                  torch.quantization.quantize_dynamic untuk inferensi int8 CPU.
#                  (Lihat juga kelas TorchMicroGPT di bawah.)
def init_weights(cfg: GPTConfig, seed: int = 42) -> dict[str, np.ndarray]:
    """Inisialisasi bobot acak (He-ish), float32 untuk RAM kecil."""
    rng = np.random.default_rng(seed)
    V, D, T, L, Fm = cfg.vocab_size, cfg.d_model, cfg.block_size, cfg.n_layers, cfg.ff_mult
    w: dict[str, np.ndarray] = {
        "wte": rng.normal(0, 0.02, (V, D)).astype(np.float32),
        "wpe": rng.normal(0, 0.02, (T, D)).astype(np.float32),
    }
    residual_scale = 0.02 / math.sqrt(max(1, 2 * L))
    for layer in range(L):
        p = f"L{layer}."
        w[p + "ln1_w"] = np.ones(D, dtype=np.float32)
        w[p + "ln1_b"] = np.zeros(D, dtype=np.float32)
        w[p + "qkv_w"] = rng.normal(0, 0.02, (3 * D, D)).astype(np.float32)
        w[p + "qkv_b"] = np.zeros(3 * D, dtype=np.float32)
        w[p + "att_w"] = rng.normal(0, residual_scale, (D, D)).astype(np.float32)
        w[p + "att_b"] = np.zeros(D, dtype=np.float32)
        w[p + "ln2_w"] = np.ones(D, dtype=np.float32)
        w[p + "ln2_b"] = np.zeros(D, dtype=np.float32)
        w[p + "ffn_w1"] = rng.normal(0, 0.02, (Fm * D, D)).astype(np.float32)
        w[p + "ffn_b1"] = np.zeros(Fm * D, dtype=np.float32)
        w[p + "ffn_w2"] = rng.normal(0, residual_scale, (D, Fm * D)).astype(np.float32)
        w[p + "ffn_b2"] = np.zeros(D, dtype=np.float32)
    w["ln_f_w"] = np.ones(D, dtype=np.float32)
    w["ln_f_b"] = np.zeros(D, dtype=np.float32)
    return w


def save_weights(weights: dict[str, np.ndarray], path) -> None:
    np.savez_compressed(str(path), **weights)


def load_weights(path) -> dict[str, np.ndarray]:
    with np.load(str(path)) as data:
        return {key: np.asarray(data[key], dtype=np.float32) for key in data.files}


# ------------------------------------------------------------------ NumPy forward
def forward_numpy(weights, cfg: GPTConfig, idx: np.ndarray, cache=None):
    """Forward pass. idx: (B, T) int64. Return logits (B,T,V)."""
    B, T = idx.shape
    D, H, hs = cfg.d_model, cfg.n_heads, cfg.head_dim
    x = (weights["wte"][idx] + weights["wpe"][:T]).astype(np.float32)
    mask = np.triu(np.ones((T, T), dtype=bool), 1)
    layers_cache = []

    for layer in range(cfg.n_layers):
        p = f"L{layer}."
        x_in = x
        a1, c1 = layernorm_forward(x, weights[p + "ln1_w"], weights[p + "ln1_b"], cfg.eps)
        qkv = a1 @ weights[p + "qkv_w"].T + weights[p + "qkv_b"]
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(B, T, H, hs).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, H, hs).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, H, hs).transpose(0, 2, 1, 3)
        scores = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(hs)
        scores = np.where(mask[None, None, :, :], np.float32(-1e9), scores)
        att = softmax(scores)
        y = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
        x2 = x + (y @ weights[p + "att_w"].T + weights[p + "att_b"])
        a2, c2 = layernorm_forward(x2, weights[p + "ln2_w"], weights[p + "ln2_b"], cfg.eps)
        h = a2 @ weights[p + "ffn_w1"].T + weights[p + "ffn_b1"]
        ha = gelu(h)
        x = x2 + (ha @ weights[p + "ffn_w2"].T + weights[p + "ffn_b2"])
        layers_cache.append({
            "x_in": x_in, "a1": a1, "c1": c1, "q": q, "k": k, "v": v,
            "att": att, "y": y, "x2": x2, "a2": a2, "c2": c2, "h": h, "ha": ha,
        })

    xf, cf = layernorm_forward(x, weights["ln_f_w"], weights["ln_f_b"], cfg.eps)
    logits = xf @ weights["wte"].T  # weight tying
    if cache is None:
        return logits
    return logits, {
        "idx": idx, "x_final": x, "xf": xf, "cf": cf,
        "layers": layers_cache, "mask": mask,
    }


# ------------------------------------------------------------------ NumPy backward
def backward_numpy(weights, cfg: GPTConfig, cache, targets: np.ndarray):
    """Backprop manual + gradient clipping. Return (loss, grads)."""
    B, T = targets.shape
    V, D, H, hs, Fm = cfg.vocab_size, cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.ff_mult
    idx, xf, cf = cache["idx"], cache["xf"], cache["cf"]
    x_final, mask = cache["x_final"], cache["mask"]

    logits = xf @ weights["wte"].T
    pred_logits = logits[:, :-1, :]
    tgt = targets[:, 1:]
    valid = tgt != -100  # padding tidak boleh ikut dihitung
    safe_tgt = np.where(valid, tgt, 0)
    probs = softmax(pred_logits)
    rows = np.arange(B)[:, None]
    cols = np.arange(T - 1)[None, :]
    losses = -np.log(np.maximum(probs[rows, cols, safe_tgt], 1e-12))
    loss = float(losses[valid].mean()) if bool(valid.any()) else 0.0
    probs[rows, cols, safe_tgt] -= 1.0
    probs = probs * valid[..., None]
    dlogits = np.zeros_like(logits)
    dlogits[:, :-1, :] = probs / max(1, int(valid.sum()))

    grads: dict[str, np.ndarray] = {
        "wte": (dlogits.reshape(-1, V).T @ xf.reshape(-1, D)).astype(np.float32),
        "wpe": np.zeros_like(weights["wpe"]),
    }
    dx, dw, db = layernorm_backward(dlogits @ weights["wte"], x_final, cf, weights["ln_f_w"])
    grads["ln_f_w"], grads["ln_f_b"] = dw, db

    for layer in reversed(range(cfg.n_layers)):
        p = f"L{layer}."
        c = cache["layers"][layer]
        dx_out = dx

        dffn = dx_out
        grads[p + "ffn_w2"] = dffn.reshape(-1, D).T @ c["ha"].reshape(-1, Fm * D)
        grads[p + "ffn_b2"] = dffn.sum(axis=(0, 1))
        dh = (dffn @ weights[p + "ffn_w2"]) * gelu_grad(c["h"])
        grads[p + "ffn_w1"] = dh.reshape(-1, Fm * D).T @ c["a2"].reshape(-1, D)
        grads[p + "ffn_b1"] = dh.sum(axis=(0, 1))
        da2 = dh @ weights[p + "ffn_w1"]
        dx2_ln, dw2, db2 = layernorm_backward(
            da2, c["x2"], c["c2"], weights[p + "ln2_w"]
        )
        grads[p + "ln2_w"], grads[p + "ln2_b"] = dw2, db2

        dx2 = dx_out + dx2_ln
        dproj = dx2
        grads[p + "att_w"] = dproj.reshape(-1, D).T @ c["y"].reshape(-1, D)
        grads[p + "att_b"] = dproj.sum(axis=(0, 1))
        dy = (dproj @ weights[p + "att_w"]).reshape(B, T, H, hs).transpose(0, 2, 1, 3)
        dv = c["att"].transpose(0, 1, 3, 2) @ dy
        datt = dy @ c["v"].transpose(0, 1, 3, 2)
        dscores = c["att"] * (datt - (datt * c["att"]).sum(axis=-1, keepdims=True))
        dscores = dscores / math.sqrt(hs)
        dscores = np.where(mask[None, None, :, :], np.float32(0.0), dscores)
        dq = dscores @ c["k"]
        dk = dscores.transpose(0, 1, 3, 2) @ c["q"]
        dq = dq.transpose(0, 2, 1, 3).reshape(B, T, D)
        dk = dk.transpose(0, 2, 1, 3).reshape(B, T, D)
        dv = dv.transpose(0, 2, 1, 3).reshape(B, T, D)
        dqkv = np.concatenate([dq, dk, dv], axis=-1)
        grads[p + "qkv_w"] = dqkv.reshape(-1, 3 * D).T @ c["a1"].reshape(-1, D)
        grads[p + "qkv_b"] = dqkv.sum(axis=(0, 1))
        da1 = dqkv @ weights[p + "qkv_w"]
        dx_att, dw1, db1 = layernorm_backward(
            da1, c["x_in"], c["c1"], weights[p + "ln1_w"]
        )
        grads[p + "ln1_w"], grads[p + "ln1_b"] = dw1, db1
        dx = dx2 + dx_att

    np.add.at(grads["wte"], idx.reshape(-1), dx.reshape(-1, D))
    np.add.at(grads["wpe"], np.arange(T), dx.sum(axis=0))

    total_norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
    if total_norm > 1.0:
        scale = 1.0 / total_norm
        for key in grads:
            grads[key] *= scale
    return loss, grads


class Adam:
    """Adam optimizer murni NumPy (tanpa torch)."""

    def __init__(self, weights, lr: float = 3e-4, betas=(0.9, 0.95), eps: float = 1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, betas[0], betas[1], eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in weights.items()}
        self.v = {k: np.zeros_like(v) for k, v in weights.items()}

    def step(self, weights, grads) -> None:
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for key in weights:
            g = grads[key].astype(np.float32)
            self.m[key] = self.b1 * self.m[key] + (1.0 - self.b1) * g
            self.v[key] = self.b2 * self.v[key] + (1.0 - self.b2) * (g * g)
            mh = self.m[key] / bc1
            vh = self.v[key] / bc2
            weights[key] -= (self.lr * mh / (np.sqrt(vh) + self.eps)).astype(np.float32)


# ------------------------------------------------------------------ Torch backend
if HAS_TORCH:  # pragma: no cover - tergantung environment

    class TorchMicroGPT(nn.Module):
        """Versi PyTorch CPU dari arsitektur yang sama (autograd + AdamW)."""

        def __init__(self, cfg: GPTConfig, weights: dict[str, np.ndarray] | None = None):
            super().__init__()
            self.cfg = cfg
            if weights is None:
                weights = init_weights(cfg)
            self.p = nn.ParameterDict({
                k: nn.Parameter(torch.from_numpy(np.array(v, dtype=np.float32).copy()))
                for k, v in weights.items()
            })

        def forward(self, idx, targets=None):
            p, cfg = self.p, self.cfg
            B, T = idx.shape
            D, H, hs = cfg.d_model, cfg.n_heads, cfg.head_dim
            x = p["wte"][idx] + p["wpe"][:T]
            mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=idx.device), 1)
            for layer in range(cfg.n_layers):
                q = f"L{layer}."
                a1 = F.layer_norm(x, (D,), p[q + "ln1_w"], p[q + "ln1_b"], cfg.eps)
                qkv = F.linear(a1, p[q + "qkv_w"], p[q + "qkv_b"])
                qq, kk, vv = qkv.split(D, dim=-1)
                qq = qq.view(B, T, H, hs).transpose(1, 2)
                kk = kk.view(B, T, H, hs).transpose(1, 2)
                vv = vv.view(B, T, H, hs).transpose(1, 2)
                scores = (qq @ kk.transpose(-1, -2)) / math.sqrt(hs)
                scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
                att = F.softmax(scores, dim=-1)
                y = (att @ vv).transpose(1, 2).reshape(B, T, D)
                x = x + F.linear(y, p[q + "att_w"], p[q + "att_b"])
                a2 = F.layer_norm(x, (D,), p[q + "ln2_w"], p[q + "ln2_b"], cfg.eps)
                h = F.gelu(F.linear(a2, p[q + "ffn_w1"], p[q + "ffn_b1"]))
                x = x + F.linear(h, p[q + "ffn_w2"], p[q + "ffn_b2"])
            xf = F.layer_norm(x, (D,), p["ln_f_w"], p["ln_f_b"], cfg.eps)
            logits = F.linear(xf, p["wte"])
            loss = None
            if targets is not None:
                loss = F.cross_entropy(
                    logits[:, :-1, :].reshape(-1, cfg.vocab_size),
                    targets[:, 1:].reshape(-1),
                )
            return logits, loss

        def export_weights(self) -> dict[str, np.ndarray]:
            return {k: v.detach().cpu().numpy().copy() for k, v in self.p.items()}

else:
    TorchMicroGPT = None


# ------------------------------------------------------------------ sampling
def sample_from_logits(logits, temperature: float = 0.8, top_k: int = 20, rng=None):
    """Ambil token berikutnya; temperature=0 -> greedy."""
    rng = rng or np.random.default_rng()
    vec = np.asarray(logits, dtype=np.float32)
    if temperature <= 0:
        return int(np.argmax(vec))
    if top_k > 0:
        k = min(top_k, len(vec))
        idx = np.argpartition(vec, -k)[-k:]
        filtered = np.full_like(vec, -1e9)
        filtered[idx] = vec[idx]
        vec = filtered
    scaled = (vec - vec.max()) / max(temperature, 1e-6)
    probs = softmax(scaled)
    return int(rng.choice(len(probs), p=probs))


def generate_numpy(weights, cfg: GPTConfig, ids, max_new_tokens: int = 80,
                   temperature: float = 0.8, top_k: int = 20, end_id: int = -1,
                   seed=None) -> list[int]:
    """Generate token-demi-token (context dibatasi block_size)."""
    rng = np.random.default_rng(seed)
    current = [int(i) for i in ids]
    for _ in range(int(max_new_tokens)):
        window = current[-cfg.block_size:]
        logits = forward_numpy(weights, cfg, np.array([window], dtype=np.int64))
        nxt = sample_from_logits(logits[0, -1], temperature, top_k, rng)
        if end_id >= 0 and nxt == end_id:
            break
        current.append(nxt)
    return current
