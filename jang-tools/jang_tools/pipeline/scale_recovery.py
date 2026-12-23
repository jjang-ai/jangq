"""Frozen-code scale recovery: interleaved layer reconstruction & Dynamic-KL distillation.

Zero wire-format changes: discrete quantized weight codes remain completely frozen
while only continuous parameters (affine scales/biases, JANGH row scales, JANGT
row/column scales & outlier columns, and layer norms) are optimized.

Two recovery stages:
  1. Interleaved Per-Layer Scale Reconstruction:
     Immediately after quantizing layer ``L``, minimizes MSE between the quantized
     layer output ``layer_q(x_q)`` and full-precision reference output ``y_fp``
     through all layer nonlinearities, retaining the best validation checkpoint.
     The reconstructed outputs become ``x_q`` for layer ``L + 1``.

  2. Whole-Model Candidate-Wise Dynamic-KL Scale Distillation:
     Jointly optimizes all continuous scale/norm parameters across the model on
     response-masked tokens using a strictly non-negative Bregman forward/reverse
     dynamic KL loss over the union of top-K teacher + student candidates plus a
     lumped tail bucket, with optional speculative tap-layer cosine preservation
     and dual ID + OOD validation checkpoint selection.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mismatch_gptq import h32_torch, odd_cubic_codebook, unpack_bitstream_np


# ---------------------------------------------------------------------------
# Frozen-code differentiable linear wrappers (zero format change!)
# ---------------------------------------------------------------------------
class FrozenCodeAffineLinear(nn.Module):
    """Differentiable affine linear whose uint8 codes stay frozen while normalized scale/bias factors train."""

    def __init__(
        self,
        codes_u8: torch.Tensor,
        scales: torch.Tensor,
        biases: torch.Tensor,
        *,
        group_size: int = 64,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.group_size = int(group_size)
        self.register_buffer("codes_u8", codes_u8.to(dtype=torch.uint8).contiguous())
        self.register_buffer("base_scales", scales.detach().float().clone())
        self.register_buffer("base_biases", biases.detach().float().clone())
        # Optimize dimensionless O(1) scale multiplier & scale-normalized bias shift so
        # one uniform LR works identically across 2/3/4/6/8-bit tensors of any magnitude.
        self.scale_mult = nn.Parameter(torch.ones_like(self.base_scales))
        self.bias_step = nn.Parameter(torch.zeros_like(self.base_biases))
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().float().clone())
        else:
            self.bias = None

    @property
    def scales(self) -> torch.Tensor:
        return self.base_scales * self.scale_mult

    @property
    def biases(self) -> torch.Tensor:
        return self.base_biases + self.bias_step * self.base_scales

    @classmethod
    def from_packed(
        cls,
        packed_u32,
        scales: torch.Tensor,
        biases: torch.Tensor,
        *,
        bits: int,
        group_size: int = 64,
        bias: Optional[torch.Tensor] = None,
    ) -> "FrozenCodeAffineLinear":
        p_np = packed_u32.detach().cpu().numpy() if isinstance(packed_u32, torch.Tensor) else packed_u32
        K = scales.shape[-1] * group_size
        codes = torch.from_numpy(unpack_bitstream_np(p_np, bits, K)).to(device=scales.device)
        return cls(codes, scales, biases, group_size=group_size, bias=bias)

    def materialize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        N, K = self.codes_u8.shape
        G = K // self.group_size
        q = self.codes_u8.to(dtype=torch.float32).reshape(N, G, self.group_size)
        w = (q * self.scales.unsqueeze(-1) + self.biases.unsqueeze(-1)).reshape(N, K)
        return w.to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.materialize_weight(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class FrozenCodeJANGHLinear(nn.Module):
    """Differentiable JANGH (H32 odd-cubic) linear with frozen codes and trainable O(1) row scale multipliers."""

    def __init__(
        self,
        codes_u8: torch.Tensor,
        scales: torch.Tensor,
        *,
        bits: int = 2,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.bits = int(bits)
        cb = torch.from_numpy(odd_cubic_codebook(bits)).to(device=scales.device, dtype=torch.float32)
        self.register_buffer("codes_u8", codes_u8.to(dtype=torch.uint8).contiguous())
        self.register_buffer("codebook", cb)
        s1d = scales.detach().float().reshape(-1).clone()
        self.register_buffer("base_scales", s1d)
        self.scale_mult = nn.Parameter(torch.ones_like(s1d))
        self.bias = nn.Parameter(bias.detach().float().clone()) if bias is not None else None

    @property
    def scales(self) -> torch.Tensor:
        return self.base_scales * self.scale_mult

    @classmethod
    def from_packed(
        cls,
        packed_u32_3d,
        scales_2d: torch.Tensor,
        *,
        bits: int,
        in_features: int,
        bias: Optional[torch.Tensor] = None,
    ) -> "FrozenCodeJANGHLinear":
        p_np = packed_u32_3d.detach().cpu().numpy() if isinstance(packed_u32_3d, torch.Tensor) else packed_u32_3d
        p2d = p_np[0] if p_np.ndim == 3 else p_np
        codes = torch.from_numpy(unpack_bitstream_np(p2d, bits, in_features)).to(device=scales_2d.device)
        return cls(codes, scales_2d, bits=bits, bias=bias)

    def materialize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        wr = self.codebook[self.codes_u8.long()] * self.scales.unsqueeze(-1)
        return h32_torch(wr).to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.materialize_weight(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class FrozenCodeJANGTLinear(nn.Module):
    """Differentiable JANGT trellis linear with frozen decoded unit values and trainable O(1) multipliers.

    ``unit_values_rot`` holds the frozen normalized trellis values in the H128-rotated basis
    ``(N, K)``; only ``row_scale_mult (N,)``, optional ``col_scales (K,)``, and optional dense
    outlier weights ``out_w (N, n_out)`` receive gradients.
    """

    def __init__(
        self,
        unit_values_rot: torch.Tensor,
        row_scales: torch.Tensor,
        signs: torch.Tensor,
        *,
        hadamard_block: int = 128,
        col_scales: Optional[torch.Tensor] = None,
        out_cols: Optional[torch.Tensor] = None,
        out_w: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.hadamard_block = int(hadamard_block)
        self.register_buffer("unit_values_rot", unit_values_rot.detach().float().contiguous())
        self.register_buffer("signs", signs.detach().float().contiguous())
        self.register_buffer("base_row_scales", row_scales.detach().float().clone())
        self.row_scale_mult = nn.Parameter(torch.ones_like(self.base_row_scales))
        self.col_scales = (
            nn.Parameter(col_scales.detach().float().clone()) if col_scales is not None else None
        )
        if out_cols is not None and out_cols.numel() > 0 and out_w is not None:
            self.register_buffer("out_cols", out_cols.detach().long().contiguous())
            self.out_w = nn.Parameter(out_w.detach().float().clone())
        else:
            self.register_buffer("out_cols", torch.empty((0,), dtype=torch.long, device=row_scales.device))
            self.out_w = None
        self.bias = nn.Parameter(bias.detach().float().clone()) if bias is not None else None

        # Precompute normalized Hadamard matrix for this block size
        H = torch.tensor([[1.0]], dtype=torch.float32, device=row_scales.device)
        while H.shape[0] < self.hadamard_block:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        self.register_buffer("H_blk", H / (self.hadamard_block ** 0.5))

    @property
    def row_scales(self) -> torch.Tensor:
        return self.base_row_scales * self.row_scale_mult

    def materialize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        N, K = self.unit_values_rot.shape
        wr = self.unit_values_rot * self.row_scales.unsqueeze(-1)
        w = (wr.reshape(N, K // self.hadamard_block, self.hadamard_block) @ self.H_blk).reshape(N, K)
        w = w * self.signs.unsqueeze(0)
        if self.out_w is not None and self.out_cols.numel() > 0:
            w = w.clone()
            w[:, self.out_cols] = self.out_w
        if self.col_scales is not None:
            w = w * self.col_scales.unsqueeze(0)
        return w.to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.materialize_weight(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


# ---------------------------------------------------------------------------
# Stage A: Interleaved Per-Layer Scale Reconstruction
# ---------------------------------------------------------------------------
@dataclass
class LayerReconConfig:
    epochs: int = 2
    lr: float = 2e-3
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    rel_l2_weight: float = 0.1
    train_norms: bool = True


def collect_continuous_scale_params(
    module: nn.Module, *, include_norms: bool = True
) -> list[nn.Parameter]:
    """Return ONLY continuous scale/bias/outlier/norm parameters, leaving discrete codes frozen."""
    params: list[nn.Parameter] = []
    seen: set[int] = set()
    for name, mod in module.named_modules():
        if isinstance(mod, (FrozenCodeAffineLinear, FrozenCodeJANGHLinear, FrozenCodeJANGTLinear)):
            for p in mod.parameters(recurse=False):
                if p.requires_grad and id(p) not in seen:
                    params.append(p)
                    seen.add(id(p))
        elif include_norms and ("norm" in name.lower() or "layernorm" in type(mod).__name__.lower() or "rmsnorm" in type(mod).__name__.lower()):
            for p in mod.parameters(recurse=False):
                if p.requires_grad and id(p) not in seen:
                    params.append(p)
                    seen.add(id(p))
    return params


def reconstruct_layer_scales(
    layer_q: nn.Module,
    train_pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    val_pairs: Optional[Sequence[tuple[torch.Tensor, torch.Tensor]]] = None,
    *,
    config: LayerReconConfig = LayerReconConfig(),
    forward_fn: Optional[Callable[[nn.Module, torch.Tensor], torch.Tensor]] = None,
) -> dict:
    """Fine-tune continuous scales of ``layer_q`` to match FP outputs ``y_fp`` on ``(x_q, y_fp)``.

    Keeps the lowest validation-loss checkpoint (guarantees zero regression vs pre-recon).
    """
    call = forward_fn or (lambda m, x: m(x))
    params = collect_continuous_scale_params(layer_q, include_norms=config.train_norms)
    if not params or not train_pairs:
        return {"status": "skipped", "num_params": 0}

    eval_set = val_pairs if val_pairs else train_pairs

    @torch.no_grad()
    def _eval_loss() -> float:
        tot = 0.0
        n_el = 0
        for xq, yfp in eval_set:
            yq = call(layer_q, xq).float()
            yf = yfp.float()
            diff = yq - yf
            tot += float((diff * diff).sum().item())
            n_el += int(yf.numel())
        return tot / max(n_el, 1)

    init_loss = _eval_loss()
    best_loss = init_loss
    best_state = {i: p.detach().clone() for i, p in enumerate(params)}

    opt = torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
    total_steps = max(1, config.epochs * len(train_pairs))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=config.lr * 0.05)

    for _epoch in range(config.epochs):
        for xq, yfp in train_pairs:
            opt.zero_grad(set_to_none=True)
            yq = call(layer_q, xq).float()
            yf = yfp.float()
            mse = F.mse_loss(yq, yf)
            if config.rel_l2_weight > 0.0:
                rel = torch.norm(yq - yf) / torch.norm(yf).clamp_min(1e-8)
                loss = mse + config.rel_l2_weight * mse.detach().clamp_min(1e-8) * rel
            else:
                loss = mse
            loss.backward()
            if config.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(params, config.grad_clip)
            opt.step()
            sched.step()

        val_loss = _eval_loss()
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {i: p.detach().clone() for i, p in enumerate(params)}

    with torch.no_grad():
        for i, p in enumerate(params):
            p.copy_(best_state[i])

    return {
        "status": "ok",
        "num_params": sum(p.numel() for p in params),
        "init_val_mse": init_loss,
        "best_val_mse": best_loss,
        "reduction_pct": (1.0 - best_loss / max(init_loss, 1e-30)) * 100.0,
    }


# ---------------------------------------------------------------------------
# Stage B: Candidate-Wise Dynamic-KL Loss & Whole-Model Scale Distillation
# ---------------------------------------------------------------------------
def dynamic_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    response_mask: Optional[torch.Tensor] = None,
    top_k: int = 64,
    gamma: float = 1.0,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Candidate-wise dynamic forward/reverse KL over union top-K + lumped tail bucket.

    At each response position:
      - Forms candidate union ``U = TopK(teacher, K) U TopK(student, K)`` plus a single
        lumped tail probability bin so full-vocabulary mass is preserved at O(K) memory.
      - Uses strictly non-negative per-bin Bregman KL terms:
            d_fwd(p, q) = p * log(p / q) - p + q >= 0   (fixes underprediction)
            d_rev(p, q) = q * log(q / p) - q + p >= 0   (suppresses overprediction)
      - Blends per candidate with detached adaptive weight ``w = p^gamma / (p^gamma + q^gamma)``
        so bins where ``p > q`` emphasize forward KL and bins where ``q > p`` emphasize
        reverse KL.

    Returns ``(scalar_loss, metrics_dict)``.
    """
    s_flat = student_logits.reshape(-1, student_logits.shape[-1]).float()
    t_flat = teacher_logits.reshape(-1, teacher_logits.shape[-1]).float()

    if response_mask is not None:
        m = response_mask.reshape(-1).bool()
        if not torch.any(m):
            zero = s_flat.sum() * 0.0
            return zero, {"dyn_kl": 0.0, "fwd_kl": 0.0, "rev_kl": 0.0, "positions": 0}
        s_flat = s_flat[m]
        t_flat = t_flat[m]

    V = s_flat.shape[-1]
    k_eff = min(int(top_k), V)

    t_lse = torch.logsumexp(t_flat, dim=-1, keepdim=True)
    s_lse = torch.logsumexp(s_flat, dim=-1, keepdim=True)

    if k_eff * 2 >= V:
        # Small vocab: compute exact full-vocab dynamic KL without union deduplication.
        log_p = t_flat - t_lse
        log_q = s_flat - s_lse
        p = torch.exp(log_p).clamp_min(eps)
        q = torch.exp(log_q).clamp_min(eps)
    else:
        _, t_idx = torch.topk(t_flat, k=k_eff, dim=-1)
        _, s_idx = torch.topk(s_flat, k=k_eff, dim=-1)
        cat_idx = torch.cat([t_idx, s_idx], dim=-1)  # [M, 2K]
        # Deduplicate indices per row via sort + adjacent inequality mask
        sorted_idx, _ = torch.sort(cat_idx, dim=-1)
        is_unique = torch.ones_like(sorted_idx, dtype=torch.bool)
        is_unique[:, 1:] = sorted_idx[:, 1:] != sorted_idx[:, :-1]

        t_u_lp = torch.gather(t_flat, -1, sorted_idx) - t_lse
        s_u_lp = torch.gather(s_flat, -1, sorted_idx) - s_lse

        p_u = torch.where(is_unique, torch.exp(t_u_lp), torch.zeros_like(t_u_lp))
        q_u = torch.where(is_unique, torch.exp(s_u_lp), torch.zeros_like(s_u_lp))

        p_tail = (1.0 - p_u.sum(dim=-1, keepdim=True)).clamp_min(eps)
        q_tail = (1.0 - q_u.sum(dim=-1, keepdim=True)).clamp_min(eps)

        p = torch.cat([p_u, p_tail], dim=-1)
        q = torch.cat([q_u, q_tail], dim=-1)
        log_p = torch.cat([torch.where(is_unique, t_u_lp, torch.zeros_like(t_u_lp)), torch.log(p_tail)], dim=-1)
        log_q = torch.cat([torch.where(is_unique, s_u_lp, torch.zeros_like(s_u_lp)), torch.log(q_tail)], dim=-1)

        # Mask out duplicate slots cleanly
        valid_mask = torch.cat([is_unique, torch.ones((is_unique.shape[0], 1), dtype=torch.bool, device=is_unique.device)], dim=-1)
        p_safe = torch.where(valid_mask, p.clamp_min(eps), torch.ones_like(p))
        q_safe = torch.where(valid_mask, q.clamp_min(eps), torch.ones_like(q))
        log_p = torch.where(valid_mask, log_p, torch.zeros_like(log_p))
        log_q = torch.where(valid_mask, log_q, torch.zeros_like(log_q))

        d_fwd = torch.where(valid_mask, (p_safe * (log_p - log_q) - p_safe + q_safe).clamp_min(0.0), torch.zeros_like(p))
        d_rev = torch.where(valid_mask, (q_safe * (log_q - log_p) - q_safe + p_safe).clamp_min(0.0), torch.zeros_like(p))
        with torch.no_grad():
            pg = p_safe.pow(gamma)
            qg = q_safe.pow(gamma)
            w = pg / (pg + qg + eps)
        dyn_per_tok = (w * d_fwd + (1.0 - w) * d_rev).sum(dim=-1)
        fwd_per_tok = d_fwd.sum(dim=-1)
        rev_per_tok = d_rev.sum(dim=-1)
        loss = dyn_per_tok.mean()
        return loss, {
            "dyn_kl": float(loss.detach().item()),
            "fwd_kl": float(fwd_per_tok.detach().mean().item()),
            "rev_kl": float(rev_per_tok.detach().mean().item()),
            "positions": int(s_flat.shape[0]),
        }

    # Exact full-vocab branch
    d_fwd = (p * (log_p - log_q) - p + q).clamp_min(0.0)
    d_rev = (q * (log_q - log_p) - q + p).clamp_min(0.0)
    with torch.no_grad():
        pg = p.pow(gamma)
        qg = q.pow(gamma)
        w = pg / (pg + qg + eps)
    dyn_per_tok = (w * d_fwd + (1.0 - w) * d_rev).sum(dim=-1)
    loss = dyn_per_tok.mean()
    return loss, {
        "dyn_kl": float(loss.detach().item()),
        "fwd_kl": float(d_fwd.sum(dim=-1).detach().mean().item()),
        "rev_kl": float(d_rev.sum(dim=-1).detach().mean().item()),
        "positions": int(s_flat.shape[0]),
    }


@dataclass
class DistillConfig:
    epochs: int = 2
    lr: float = 5e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    top_k: int = 64
    gamma: float = 1.0
    tap_cosine_weight: float = 0.0
    ood_max_regression: float = 0.002  # reject checkpoint if OOD KL rises above init + margin
    train_norms: bool = True


def distill_model_scales(
    student_model: nn.Module,
    train_batches: Sequence[dict],
    val_id_batches: Sequence[dict],
    *,
    val_ood_batches: Optional[Sequence[dict]] = None,
    config: DistillConfig = DistillConfig(),
    forward_fn: Optional[Callable[[nn.Module, dict], tuple[torch.Tensor, Optional[dict[int, torch.Tensor]]]]] = None,
) -> dict:
    """Whole-model frozen-code scale distillation under Dynamic KL + dual ID/OOD gate.

    Each batch dict contains:
      - ``inputs``: passed to ``forward_fn(model, batch)`` -> ``(student_logits, optional_taps)``
      - ``teacher_logits``: reference FP logits ``[B, S, V]``
      - ``response_mask`` (optional): boolean mask ``[B, S]`` excluding prompt tokens
      - ``teacher_taps`` (optional): ``{layer_idx: fp_hidden}`` for speculative tap preservation
    """
    call = forward_fn or (lambda m, b: (m(b["inputs"]), None))
    params = collect_continuous_scale_params(student_model, include_norms=config.train_norms)
    if not params or not train_batches:
        return {"status": "skipped", "num_params": 0}

    @torch.no_grad()
    def _eval_split(batches: Sequence[dict]) -> dict[str, float]:
        if not batches:
            return {"dyn_kl": 0.0, "fwd_kl": 0.0, "rev_kl": 0.0, "positions": 0}
        dyn_sum = fwd_sum = rev_sum = 0.0
        pos_sum = 0
        for b in batches:
            s_log, _ = call(student_model, b)
            _, met = dynamic_kl_loss(
                s_log,
                b["teacher_logits"],
                response_mask=b.get("response_mask"),
                top_k=config.top_k,
                gamma=config.gamma,
            )
            n = met["positions"]
            dyn_sum += met["dyn_kl"] * n
            fwd_sum += met["fwd_kl"] * n
            rev_sum += met["rev_kl"] * n
            pos_sum += n
        denom = float(max(pos_sum, 1))
        return {
            "dyn_kl": dyn_sum / denom,
            "fwd_kl": fwd_sum / denom,
            "rev_kl": rev_sum / denom,
            "positions": pos_sum,
        }

    init_id = _eval_split(val_id_batches)
    init_ood = _eval_split(val_ood_batches) if val_ood_batches else None
    best_id_kl = init_id["fwd_kl"]
    best_ood_kl = init_ood["fwd_kl"] if init_ood is not None else None
    best_state = {i: p.detach().clone() for i, p in enumerate(params)}
    epoch_history = []

    opt = torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
    total_steps = max(1, config.epochs * len(train_batches))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=config.lr * 0.05)

    for ep in range(1, config.epochs + 1):
        for b in train_batches:
            opt.zero_grad(set_to_none=True)
            s_log, s_taps = call(student_model, b)
            loss, _ = dynamic_kl_loss(
                s_log,
                b["teacher_logits"],
                response_mask=b.get("response_mask"),
                top_k=config.top_k,
                gamma=config.gamma,
            )
            if config.tap_cosine_weight > 0.0 and s_taps and b.get("teacher_taps"):
                tap_terms = []
                for L, t_h in b["teacher_taps"].items():
                    if L in s_taps:
                        cos = F.cosine_similarity(s_taps[L].float(), t_h.float(), dim=-1)
                        tap_terms.append((1.0 - cos).mean())
                if tap_terms:
                    loss = loss + config.tap_cosine_weight * torch.stack(tap_terms).mean()
            loss.backward()
            if config.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(params, config.grad_clip)
            opt.step()
            sched.step()

        cur_id = _eval_split(val_id_batches)
        cur_ood = _eval_split(val_ood_batches) if val_ood_batches else None
        ood_ok = True
        if cur_ood is not None and init_ood is not None:
            ood_ok = cur_ood["fwd_kl"] <= (init_ood["fwd_kl"] + config.ood_max_regression)
        accepted = bool(ood_ok and cur_id["fwd_kl"] < best_id_kl)
        if accepted:
            best_id_kl = cur_id["fwd_kl"]
            best_ood_kl = cur_ood["fwd_kl"] if cur_ood is not None else None
            best_state = {i: p.detach().clone() for i, p in enumerate(params)}
        epoch_history.append(
            {
                "epoch": ep,
                "id_fwd_kl": cur_id["fwd_kl"],
                "id_dyn_kl": cur_id["dyn_kl"],
                "ood_fwd_kl": cur_ood["fwd_kl"] if cur_ood is not None else None,
                "accepted": accepted,
            }
        )

    with torch.no_grad():
        for i, p in enumerate(params):
            p.copy_(best_state[i])

    return {
        "status": "ok",
        "num_params": sum(p.numel() for p in params),
        "init_id_fwd_kl": init_id["fwd_kl"],
        "best_id_fwd_kl": best_id_kl,
        "id_kl_reduction_pct": (1.0 - best_id_kl / max(init_id["fwd_kl"], 1e-30)) * 100.0,
        "init_ood_fwd_kl": init_ood["fwd_kl"] if init_ood is not None else None,
        "best_ood_fwd_kl": best_ood_kl,
        "epochs": epoch_history,
    }
