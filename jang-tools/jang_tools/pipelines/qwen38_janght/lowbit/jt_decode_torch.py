"""Torch/numpy port of the JANGT stage-file dequant (INTERNAL, 2026-10-17) for analysis on the Spark (no MLX there).

Mirrors jang_tools.jangt.moe_encode.dequant_ragged / dequant_mx with the q38t half-bit registration (jt_patch.py):
code v2_halfbits, L=12, H128 + column signs su, per-row scale, outlier columns restored exactly, per-column cs (down).
Validated against the MLX decode by check_jt_decode (fail closed). Not a runtime path."""
from __future__ import annotations

import numpy as np
import torch

L = 12; HB = 128
MASK, ORB = 36863, 12288
MULTS = {2: 636231159, 2.5: 636231159, 3: 668265263, 1.5: 2124823417, 1: 590428815}


def kpat(K):
    if K == 1.5:
        return (4, 2)
    if K == 1:
        return (2, 2)
    if float(K).is_integer():
        return (2 * int(K), 2 * int(K))
    assert K == 2.5, K
    return (6, 4)


def step_offsets(K, T):
    p0, p1 = kpat(K)
    kb = np.array([0] + [p1 if t & 1 else p0 for t in range(1, T)], dtype=np.int64)
    return np.cumsum(kb)


def code_stats(K):
    s = np.arange(1 << L, dtype=np.uint64)
    h = (s * np.uint64(MULTS[K])) & np.uint64(0xFFFFFFFF)
    p = (h & np.uint64(MASK | (MASK << 16))) | np.uint64(ORB | (ORB << 16))
    lo = (p & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = (p >> np.uint64(16)).astype(np.uint16).view(np.float16).astype(np.float32)
    raw = np.stack([lo, hi], 1)
    return raw.mean(0).astype(np.float32), (1.0 / raw.std(0)).astype(np.float32)


def value_table(K):
    """All 2^L states -> (2,) normalized values (exactly values_of with gain 1)."""
    mu, isd = code_stats(K)
    s = np.arange(1 << L, dtype=np.uint64)
    h = (s * np.uint64(MULTS[K])) & np.uint64(0xFFFFFFFF)
    p = (h & np.uint64(MASK | (MASK << 16))) | np.uint64(ORB | (ORB << 16))
    lo = (p & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = (p >> np.uint64(16)).astype(np.uint16).view(np.float16).astype(np.float32)
    return np.stack([(lo - mu[0]) * isd[0], (hi - mu[1]) * isd[1]], 1).astype(np.float32)


def unpack_states(packed: np.ndarray, kin: int, K) -> np.ndarray:
    N, W = packed.shape; T = kin // 2; p64 = packed.astype(np.uint64); mask = np.uint64((1 << L) - 1)
    off = step_offsets(K, T); wi = off // 32; sh = (off % 32).astype(np.uint64)
    p64 = np.concatenate([p64, np.zeros((N, 1), np.uint64)], 1)
    lo = p64[:, wi] >> sh[None]
    hi = np.where(sh[None] > 0, (p64[:, wi + 1] << (np.uint64(32) - sh[None])) & np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64(0))
    return ((lo | hi) & mask).astype(np.int64)


def hadamard_matrix(n=HB):
    H = np.array([[1.0]], np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H * n ** -0.5  # Sylvester order, normalized (== mx.hadamard_transform(..., scale=n**-0.5))


_HT = {}


def dequant_expert(sf, m: str, e: int, dev="cuda") -> torch.Tensor:
    """(N, K) fp32 weight of expert e of stage module m (ragged tensors). sf: dict-like of numpy arrays."""
    off = sf[m + ".jt_off"]; kb = float(sf[m + ".jt_kbits"][e]); K = int(kb) if kb.is_integer() else kb
    scale = sf[m + ".jt_scale"]; su = sf[m + ".jt_su"]; N = scale.shape[1]; kin = su.shape[0]
    flat = sf[m + ".jt_packed"][int(off[e]):int(off[e + 1])].reshape(N, -1)
    st = torch.as_tensor(unpack_states(flat, kin, K), device=dev)
    key = (K, dev)
    if key not in _HT:
        _HT[key] = torch.as_tensor(value_table(K), device=dev)
    v = _HT[key][st].reshape(N, kin) * torch.as_tensor(scale[e].astype(np.float32), device=dev)[:, None]
    if ("H", dev) not in _HT:
        _HT[("H", dev)] = torch.as_tensor(hadamard_matrix(), device=dev)
    W = (v.reshape(N, kin // HB, HB) @ _HT[("H", dev)]).reshape(N, kin)  # symmetric H
    W = W * torch.as_tensor(su.astype(np.float32), device=dev)[None]
    oc = sf[m + ".jt_ocol"][e]; c = oc[oc >= 0]
    if len(c):
        W[:, torch.as_tensor(c.astype(np.int64), device=dev)] = torch.as_tensor(
            sf[m + ".jt_wout"][e][:, :len(c)].astype(np.float32), device=dev)
    cs = sf.get(m + ".jt_cs")
    if cs is not None:
        W = W * torch.as_tensor(cs[e].astype(np.float32), device=dev)[None]
    return W
