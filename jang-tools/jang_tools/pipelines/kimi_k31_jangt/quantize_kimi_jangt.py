#!/usr/bin/env python3
"""Phase 3B: Full Resumable Multi-GPU Kimi K3.1 Pro (v14b @ 6194fda9) Ragged JANGT Quantizer.

Architecture contract (no REAP, all 896 experts intact, ~405-420 GB target for 4x DGX Spark):
  - 31 v14b surgery carrier tensors (19 FA o_proj + 3 KDA o_proj + 9 shared_experts.down_proj):
      KEPT UNTOUCHED IN RAW BF16 (+2.2 GB vs Q8 -> 100% surgery preservation + 5s hot-swap A/B!)
  - Ultra-sensitive tensors (routers, norms, AttnRes including output_attn_res_proj, KDA gates/convs,
    24 DSA sparse indexers):
      KEPT UNTOUCHED IN RAW BF16
  - Remaining attention projections, 92x LatentMoE routed_expert_{down,up}_proj, Dense Layer 0 FFN, lm_head:
      Q8 symmetric per-row int8 + fp16 scale
  - Remaining 83 shared_experts + embed_tokens:
      Q6 group-64 packed (default, saves ~4.5 GB for KV headroom) or Q8 (--shared-bits 8)
  - Vision tower (MoonViT-V2 + mm_projector):
      Omitted by default (text-only coding/cyber build -> `KimiLinearForCausalLM` with BARE `lm_head.*`
      and `model.*` keys, stripping `language_model.` prefix; pass --keep-vision to retain VL layout)
  - All 92 x 896 = 82,432 routed experts:
      Ragged JANGT L=12 V=2 K in {0.75, 1.00, 1.25, 1.50, 2.00} per expert_allocation_plan.json,
      encoded in parallel across all visible B300 GPUs using cuda_jangt shared-memory Viterbi!

Also writes carriers/v14b_31_carriers.safetensors (outside bundle root!) and optionally extracts
carriers/orig_31_carriers.safetensors from Moonshot base shards for 5-second base <-> v14b A/B in Phase 4.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from bakeoff_1layer import dequant_mxfp4
from cuda_jangt.jangt_ext import encode_expert_matrix, load_cuda_ext

# Exact 31 v14b surgery carrier tensors (bare model.layers.* suffix; works with or without language_model. prefix)
V14B_CARRIER_SUFFIXES: set[str] = (
    {
        f"model.layers.{L}.self_attn.o_proj.weight"
        for L in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 58, 59, 60, 62, 63, 67, 71, 75)
    }
    | {
        f"model.layers.{L}.block_sparse_moe.shared_experts.down_proj.weight"
        for L in (54, 55, 56, 57, 58, 59, 68, 69, 70)
    }
)


def strip_lang_prefix(name: str, keep_vision: bool) -> str:
    if not keep_vision and name.startswith("language_model."):
        return name[len("language_model.") :]
    return name


def is_v14b_carrier(name: str) -> bool:
    norm = name[len("language_model.") :] if name.startswith("language_model.") else name
    return norm in V14B_CARRIER_SUFFIXES


def classify_non_expert_tensor(name: str, shared_bits: int = 6, head_embed_bf16: bool = True) -> str:
    """Return exact precision policy for any non-routed-expert tensor: 'bf16', 'q8', or 'q6'."""
    if is_v14b_carrier(name):
        return "bf16"
    # Keep untied lm_head + embed_tokens in untouched BF16 when head_embed_bf16=True (+2.6 GB total = +660 MB/Spark):
    # DSpark & DFlash2 set has_own_embed_tokens=False / has_own_lm_head=False and alias them directly!
    if head_embed_bf16 and ("lm_head" in name or "embed_tokens" in name):
        return "bf16"
    # Always raw BF16: 1D norms/biases, routers, AttnRes (including output_attn_res_proj), KDA gates/convs, DSA indexers
    if any(
        tok in name
        for tok in (
            "norm",
            ".gate.",
            "res_proj",
            "A_log",
            "dt_bias",
            "conv1d",
            ".f_a_proj",
            ".f_b_proj",
            ".b_proj",
            ".indexer.",
        )
    ):
        return "bf16"
    if ".shared_experts." in name or "embed_tokens" in name:
        return "q6" if shared_bits == 6 else "q8"
    # Remaining 2D linears: attention q/k/v/o/g/kv, LatentMoE up/down, dense L0 FFN, untied lm_head (if q8 mode)
    return "q8"


def quantize_affine_q8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric int8 quantization -> (int8, float16 scale)."""
    wf = w.float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = amax / 127.0
    q = torch.round(wf / scale).clamp(-127, 127).to(torch.int8)
    return q.cpu().contiguous(), scale.squeeze(-1).to(torch.float16).cpu().contiguous()


def quantize_packed_q6(w: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group-64 affine 6-bit quantization (packed 4x 6-bit into 3 uint8 bytes, exact 6.0 bpw + fp16 scale/bias)."""
    wf = w.float()
    N, K = wf.shape
    assert K % group_size == 0 and group_size % 4 == 0
    wg = wf.reshape(N, K // group_size, group_size)
    mn = wg.amin(dim=-1, keepdim=True)
    mx = wg.amax(dim=-1, keepdim=True)
    scale = ((mx - mn) / 63.0).clamp_min(1e-12)
    q = torch.round((wg - mn) / scale).clamp(0, 63).to(torch.uint8).reshape(N, K // 4, 4)
    # Pack 4 x 6-bit -> 3 bytes: b0 = q0 | (q1<<6), b1 = (q1>>2) | (q2<<4), b2 = (q2>>4) | (q3<<2)
    b0 = (q[..., 0] & 0x3F) | ((q[..., 1] & 0x03) << 6)
    b1 = ((q[..., 1] >> 2) & 0x0F) | ((q[..., 2] & 0x0F) << 4)
    b2 = ((q[..., 2] >> 4) & 0x03) | ((q[..., 3] & 0x3F) << 2)
    packed = torch.stack([b0, b1, b2], dim=-1).reshape(N, (K * 3) // 4).cpu().contiguous()
    return (
        packed,
        scale.squeeze(-1).to(torch.float16).cpu().contiguous(),
        mn.squeeze(-1).to(torch.float16).cpu().contiguous(),
    )


def _emit_non_expert(out_tensors: dict[str, torch.Tensor], out_k: str, t: torch.Tensor, shared_bits: int) -> str:
    if t.ndim < 2:
        out_tensors[out_k] = t.contiguous()
        return "bf16"
    pol = classify_non_expert_tensor(out_k, shared_bits=shared_bits)
    if pol == "bf16":
        out_tensors[out_k] = t.to(torch.bfloat16).contiguous() if t.is_floating_point() else t.contiguous()
    elif pol == "q8":
        q, sc = quantize_affine_q8(t)
        base = out_k[: -len(".weight")] if out_k.endswith(".weight") else out_k
        out_tensors[f"{base}.q8_weight"] = q
        out_tensors[f"{base}.q8_scale"] = sc
    elif pol == "q6":
        pk, sc, mn = quantize_packed_q6(t, group_size=64)
        base = out_k[: -len(".weight")] if out_k.endswith(".weight") else out_k
        out_tensors[f"{base}.q6_packed"] = pk
        out_tensors[f"{base}.q6_scale"] = sc
        out_tensors[f"{base}.q6_bias"] = mn
    return pol


def quantize_moe_layer_shard(
    layer_idx: int,
    src_shard: Path,
    out_shard: Path,
    k_per_expert: list[float],
    h_diag_path: Path | None,
    devices: list[torch.device],
    shared_bits: int = 6,
    keep_vision: bool = False,
) -> dict:
    """Quantize one complete MoE layer shard (L1..L92) across all visible GPUs."""
    t0 = time.perf_counter()
    out_prefix = f"{'language_model.' if keep_vision else ''}model.layers.{layer_idx}."
    out_tensors: dict[str, torch.Tensor] = {}

    w13_hdiag = None
    w2_hdiag = None
    if h_diag_path is not None and h_diag_path.exists():
        with safe_open(str(h_diag_path), framework="pt", device="cpu") as hf:
            w13_hdiag = hf.get_tensor("w13_hdiag")  # (896, 3584)
            w2_hdiag = hf.get_tensor("w2_hdiag")    # (896, 3072)

    raw_non_exp: dict[str, torch.Tensor] = {}
    exp_packed: dict[tuple[int, str], torch.Tensor] = {}
    exp_scale: dict[tuple[int, str], torch.Tensor] = {}
    with safe_open(str(src_shard), framework="pt", device="cpu") as f:
        for k in f.keys():
            if ".block_sparse_moe.experts." in k:
                rest = k.split(".block_sparse_moe.experts.", 1)[1]
                e_s, proj, suf = rest.split(".", 2)
                e = int(e_s)
                if suf == "weight_packed":
                    exp_packed[(e, proj)] = f.get_tensor(k)
                elif suf == "weight_scale":
                    exp_scale[(e, proj)] = f.get_tensor(k)
            else:
                raw_non_exp[strip_lang_prefix(k, keep_vision)] = f.get_tensor(k)

    # 1. Process non-expert tensors (strictly preserving 31 v14b carriers + criticals in raw BF16!)
    for out_k, t in raw_non_exp.items():
        _emit_non_expert(out_tensors, out_k, t, shared_bits=shared_bits)

    # 2. Quantize all 896 routed experts in parallel across available GPUs
    gen_gu = torch.Generator(device="cpu").manual_seed(10000 + layer_idx * 2)
    su_gu = torch.randint(0, 2, (3584,), generator=gen_gu, dtype=torch.int8) * 2 - 1
    gen_dn = torch.Generator(device="cpu").manual_seed(10000 + layer_idx * 2 + 1)
    su_dn = torch.randint(0, 2, (3072,), generator=gen_dn, dtype=torch.int8) * 2 - 1

    out_tensors[f"{out_prefix}block_sparse_moe.experts.jt_su_gu"] = su_gu
    out_tensors[f"{out_prefix}block_sparse_moe.experts.jt_su_dn"] = su_dn

    n_gpu = len(devices)
    expert_chunks = [list(range(g, 896, n_gpu)) for g in range(n_gpu)]

    def worker(gpu_idx: int, e_ids: list[int]) -> dict[str, torch.Tensor]:
        dev = devices[gpu_idx]
        ctx = torch.cuda.device(dev) if dev.type == "cuda" else None
        if ctx is not None:
            ctx.__enter__()
        try:
            su_gu_g = su_gu.to(dev)
            su_dn_g = su_dn.to(dev)
            local_out: dict[str, torch.Tensor] = {}
            for e in e_ids:
                kb = float(k_per_expert[e])
                for proj in ("w1", "w2", "w3"):
                    W = dequant_mxfp4(exp_packed[(e, proj)], exp_scale[(e, proj)], dev)
                    h_d = (
                        (w2_hdiag[e] if w2_hdiag is not None else None)
                        if proj == "w2"
                        else (w13_hdiag[e] if w13_hdiag is not None else None)
                    )
                    su_use = su_dn_g if proj == "w2" else su_gu_g
                    enc = encode_expert_matrix(W, K=kb, h_diag=h_d, su=su_use, use_cuda_ext=(dev.type == "cuda"))
                    ep = f"{out_prefix}block_sparse_moe.experts.{e}.{proj}"
                    local_out[f"{ep}.jt_packed"] = enc["packed"].cpu().contiguous()
                    local_out[f"{ep}.jt_scale"] = enc["scale"].cpu().contiguous()
                    local_out[f"{ep}.jt_inv_dpre"] = enc["inv_dpre"].cpu().contiguous()
            return local_out
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)

    with ThreadPoolExecutor(max_workers=n_gpu) as pool:
        futs = [pool.submit(worker, gi, chunk) for gi, chunk in enumerate(expert_chunks)]
        for fut in futs:
            out_tensors.update(fut.result())

    out_tensors[f"{out_prefix}block_sparse_moe.experts.jt_kbits"] = torch.tensor(k_per_expert, dtype=torch.float16)

    tmp_path = out_shard.with_suffix(".safetensors.tmp")
    save_file(out_tensors, str(tmp_path))
    tmp_path.replace(out_shard)

    dt = time.perf_counter() - t0
    sz_gb = out_shard.stat().st_size / 1e9
    return {"layer": layer_idx, "shard": out_shard.name, "size_gb": round(sz_gb, 3), "sec": round(dt, 1)}


def _build_output_config(src_cfg: dict, keep_vision: bool, shared_bits: int, target_gb: float | None) -> dict:
    qcfg = {
        "quant_method": "jangt_kimi_k31",
        "format": "jangt_l12_v2_ragged",
        "trellis_L": 12,
        "trellis_V": 2,
        "hadamard_block": 128,
        "shared_bits": shared_bits,
        "head_embed_bf16": True,
        "lm_head_bits": 16,
        "embed_tokens_bits": 16,
        "v14b_carriers_bf16": True,
        "v14b_carriers_count": len(V14B_CARRIER_SUFFIXES),
        "target_gb": target_gb,
        "source_repo": "lyber-ai/Kimi-K3.1-Pro-UNCENSORED-MXFP4",
        "source_revision": "6194fda9590f279eafb6e4c171102bd626c67921",
    }
    if keep_vision:
        cfg = json.loads(json.dumps(src_cfg))
        cfg["quantization_config"] = qcfg
        if "text_config" in cfg:
            cfg["text_config"]["quantization_config"] = qcfg
        return cfg
    # Text-only build: promote text_config to top-level KimiLinearForCausalLM (bare lm_head, no vision tower!)
    tcfg = json.loads(json.dumps(src_cfg.get("text_config", src_cfg)))
    tcfg["architectures"] = ["KimiLinearForCausalLM"]
    tcfg["model_type"] = "kimi_linear"
    tcfg["quantization_config"] = qcfg
    tcfg["auto_map"] = {"AutoConfig": "configuration_kimi_k3.KimiLinearConfig"}
    return tcfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", type=Path, required=True, help="lyber-ai/Kimi-K3.1-Pro-UNCENSORED-MXFP4@6194fda9")
    ap.add_argument("--base-carriers-dir", type=Path, default=None, help="Optional dir with original Moonshot shards to extract 31-tensor base backup")
    ap.add_argument("--plan", type=Path, required=True, help="expert_allocation_plan.json from allocate_experts.py")
    ap.add_argument("--calib-stats-dir", type=Path, default=None, help="Dir containing h_diag_L01..L92.safetensors")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shared-bits", type=int, default=6, choices=(6, 8))
    ap.add_argument("--keep-vision", action="store_true")
    ap.add_argument("--layers", type=str, default="0-92", help="Layer range to process, e.g. 0-92 or 1-1 for test")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_gpu = torch.cuda.device_count()
    devices = [torch.device(f"cuda:{i}") for i in range(n_gpu)] if n_gpu > 0 else [torch.device("cpu")]
    print(f"[quantize] devices={devices}, shared_bits={args.shared_bits}, keep_vision={args.keep_vision}")

    if n_gpu > 0:
        print("[quantize] pre-compiling cuda_jangt extension...")
        load_cuda_ext()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    l_lo, l_hi = [int(x) for x in args.layers.split("-")]
    total_shards = 96 if args.keep_vision else 94
    v14b_carriers_saved: dict[str, torch.Tensor] = {}

    for L in range(l_lo, l_hi + 1):
        shard_num = L + 1
        src_shard = args.source_dir / f"model-{shard_num:05d}-of-000096.safetensors"
        out_shard = args.out_dir / f"model-{shard_num:05d}-of-{total_shards:05d}.safetensors"
        if out_shard.exists():
            print(f"[quantize] L{L:02d} already exists ({out_shard.stat().st_size/1e9:.2f} GB) — skipping")
        elif L == 0:
            out_t: dict[str, torch.Tensor] = {}
            with safe_open(str(src_shard), framework="pt", device="cpu") as f:
                for k in f.keys():
                    out_k = strip_lang_prefix(k, args.keep_vision)
                    _emit_non_expert(out_t, out_k, f.get_tensor(k), shared_bits=args.shared_bits)
            tmp = out_shard.with_suffix(".safetensors.tmp")
            save_file(out_t, str(tmp))
            tmp.replace(out_shard)
            print(f"[quantize] L00 dense -> {out_shard.name} ({out_shard.stat().st_size/1e9:.2f} GB)")
        else:
            k_list = plan["layers"][str(L)]
            h_path = (args.calib_stats_dir / f"h_diag_L{L:02d}.safetensors") if args.calib_stats_dir else None
            info = quantize_moe_layer_shard(
                L, src_shard, out_shard, k_list, h_path, devices, shared_bits=args.shared_bits, keep_vision=args.keep_vision
            )
            print(f"[quantize] L{L:02d} -> {info['shard']} ({info['size_gb']:.3f} GB in {info['sec']:.1f}s)")

        # Always collect v14b BF16 carrier backup using output key names
        with safe_open(str(src_shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                if is_v14b_carrier(k):
                    v14b_carriers_saved[strip_lang_prefix(k, args.keep_vision)] = f.get_tensor(k).to(torch.bfloat16).contiguous()

    # Shard 94: embed_tokens, lm_head, final norm, output_attn_res_norm, output_attn_res_proj
    s94_src = args.source_dir / "model-00094-of-000096.safetensors"
    s94_out = args.out_dir / f"model-00094-of-{total_shards:05d}.safetensors"
    if not s94_out.exists() and s94_src.exists():
        out_t = {}
        with safe_open(str(s94_src), framework="pt", device="cpu") as f:
            for k in f.keys():
                out_k = strip_lang_prefix(k, args.keep_vision)
                _emit_non_expert(out_t, out_k, f.get_tensor(k), shared_bits=args.shared_bits)
        tmp = s94_out.with_suffix(".safetensors.tmp")
        save_file(out_t, str(tmp))
        tmp.replace(s94_out)
        print(f"[quantize] shard 94 (embed/lm_head/norms/output_attn_res) -> {s94_out.name} ({s94_out.stat().st_size/1e9:.2f} GB)")

    # Optional vision shards (95 & 96) if --keep-vision
    if args.keep_vision:
        for sn in (95, 96):
            src_v = args.source_dir / f"model-{sn:05d}-of-000096.safetensors"
            dst_v = args.out_dir / f"model-{sn:05d}-of-00096.safetensors"
            if src_v.exists() and not dst_v.exists():
                shutil.copy2(src_v, dst_v)

    # Save v14b 31-carrier backup in subfolder (NEVER in bundle root!)
    if v14b_carriers_saved:
        cdir = args.out_dir / "carriers"
        cdir.mkdir(exist_ok=True)
        save_file(v14b_carriers_saved, str(cdir / "v14b_31_carriers.safetensors"))
        print(f"[quantize] backed up {len(v14b_carriers_saved)}/31 v14b BF16 carriers -> carriers/v14b_31_carriers.safetensors")

    # Optionally extract original Moonshot 31-carrier backup for instant 5s base <-> v14b A/B
    if args.base_carriers_dir is not None and args.base_carriers_dir.exists():
        orig_saved: dict[str, torch.Tensor] = {}
        for sp in sorted(args.base_carriers_dir.glob("model-*.safetensors")):
            with safe_open(str(sp), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if is_v14b_carrier(k):
                        orig_saved[strip_lang_prefix(k, args.keep_vision)] = f.get_tensor(k).to(torch.bfloat16).contiguous()
        if orig_saved:
            cdir = args.out_dir / "carriers"
            cdir.mkdir(exist_ok=True)
            save_file(orig_saved, str(cdir / "orig_31_carriers.safetensors"))
            print(f"[quantize] backed up {len(orig_saved)}/31 original Moonshot carriers -> carriers/orig_31_carriers.safetensors")

    # Build unified single root model.safetensors.index.json
    new_wm: dict[str, str] = {}
    total_bytes = 0
    for p in sorted(args.out_dir.glob("model-*-of-*.safetensors")):
        total_bytes += p.stat().st_size
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for k in f.keys():
                new_wm[k] = p.name
    (args.out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": new_wm}, indent=2),
        encoding="utf-8",
    )

    # Emit clean config.json (text-only KimiLinearForCausalLM when keep_vision=False)
    src_cfg = json.loads((args.source_dir / "config.json").read_text(encoding="utf-8"))
    target_gb_val = plan.get("summary", {}).get("target_total_gb", plan.get("target_gb"))
    out_cfg = _build_output_config(src_cfg, args.keep_vision, args.shared_bits, target_gb_val)
    (args.out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")

    # Copy ALL required Kimi K3 XTML tokenizer & config Python files!
    copy_files = [
        "tokenizer_config.json",
        "tiktoken.model",
        "tokenization_kimi.py",
        "encoding_k3.py",
        "generation_config.json",
        "configuration_kimi_k3.py",
    ]
    if args.keep_vision:
        copy_files += ["kimi_k3_processor.py", "kimi_k3_vision_processing.py", "media_utils.py", "preprocessor_config.json"]
    for cfg_fn in copy_files:
        src_f = args.source_dir / cfg_fn
        if src_f.exists():
            shutil.copy2(src_f, args.out_dir / cfg_fn)

    jangt_cfg = {
        "format": "jangt_l12_v2_ragged",
        "source_repo": "lyber-ai/Kimi-K3.1-Pro-UNCENSORED-MXFP4",
        "source_revision": "6194fda9590f279eafb6e4c171102bd626c67921",
        "v14b_carriers_precision": "bfloat16_untouched",
        "v14b_carriers_count": len(V14B_CARRIER_SUFFIXES),
        "shared_bits": args.shared_bits,
        "keep_vision": args.keep_vision,
        "total_weight_gb": round(total_bytes / 1e9, 3),
        "plan_summary": {k: v for k, v in plan.items() if k != "layers"},
    }
    (args.out_dir / "jangt_config.json").write_text(json.dumps(jangt_cfg, indent=2), encoding="utf-8")
    print(f"[quantize] BUNDLE COMPLETE: {total_bytes/1e9:.2f} GB -> {args.out_dir}")


if __name__ == "__main__":
    main()
