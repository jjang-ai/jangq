"""JANG / JANGH / JANGHT bundle converter for Qwen4 MoE & Qwen4-Exp (qwen4_moe / qwen4_exp).

Streams the source checkpoint lazily: sanitize -> (optional) AWQ fold ->
per-tensor quantize (Affine / JANGH H32 / JANGT H128 trellis) -> isolated PLE shards ->
16 KiB APFS-aligned incremental shard writes.

Bit map JSON format (module-path -> spec), resolved longest-prefix-first:
  {
    "default":                                      {"bits": 8, "group_size": 64},
    "language_model.layers.0.mlp.switch_mlp.gate_proj": {"mode": "jangt", "kbits": 2.5},
    "language_model.layers.0.mlp.switch_mlp.up_proj":   {"mode": "jangt", "kbits": 2.5},
    "language_model.layers.0.mlp.switch_mlp.down_proj": {"mode": "jangtq2", "bits": 3, "rotation": "hadamard32"},
    "...ple.ngram_embedding":                       {"bits": 4, "group_size": 32},
    "lm_head":                                      {"bits": 8, "group_size": 64},
    "language_model.layers.*.mlp.gate.weight":      "fp16"
  }
"*" matches any single path segment.

Norm convention: bundle stores RUNTIME (+1-applied) norm weights for Qwen4 text norms
(recorded in jang_config as norm_convention=runtime_plus1_applied). GDN linear_attn.norm
and MTP mtp.pre_fc_norm_{embedding,hidden} are strictly kept UNSHIFTED.

Usage:
  python -m jang_tools.qwen4_exp.convert --model ~/models/Qwen4-35B-A3B \
      --out ~/models/Qwen4-35B-A3B-JANGHT2.3 \
      --bit-map maps/janght2p3.json [--awq-scales scales.safetensors] [--mtp]
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import json
import shutil
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

from ..format.aligned_safetensors import (
    DEFAULT_PAGE_ALIGN,
    rewrite_aligned_safetensors,
    verify_safetensors_page_alignment,
)
from ..jangt.fractional import L_DEFAULT, V1_COMPAT_RATES, jangt_v1_header, jangt_v2_header, normalize_rate
from ..output_dir import refuse_old_shards
from ..pipeline.janght_builder import (
    COPY_ROOT_FILES,
    SIDECAR_SUBDIRS,
    _pick_shared_signs,
    encode_tensor_jangh_torch,
    encode_tensor_jangt_torch,
    jangtq_v2_header,
)
from .load import PLUS_ONE_SUFFIXES, _SHARD_RE

SHARD_BYTES = 5 * 1024**3

# Never quantize regardless of map (tiny / structurally critical / non-2D)
FORCE_KEEP_SUFFIXES = (
    "A_log", "dt_bias", "conv1d.weight", "conv1d_weight",
    ".hc_norm.weight", ".norm.weight", ".norm_key.weight", ".norm_query.weight",
    ".norm_conv.weight", ".q_norm.weight", ".k_norm.weight",
    ".q_layernorm.weight", ".k_layernorm.weight",
    ".pre_fc_norm_embedding.weight", ".pre_fc_norm_hidden.weight",
    "layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes",
    ".block_inject_weight.weight", ".shared_expert_gate.weight",
    ".input_mix_weight_down.weight", ".input_mix_weight_up.weight",
    ".pos_embed.weight", ".patch_embed.proj.bias",
)


def match_spec(path: str, bit_map: dict):
    best, best_len = None, -1
    for pat, spec in bit_map.items():
        if pat == "default":
            continue
        if fnmatch.fnmatch(path, pat) or path.startswith(pat) or fnmatch.fnmatch(path, pat + "*"):
            if len(pat) > best_len:
                best, best_len = spec, len(pat)
    return best if best is not None else bit_map.get("default", {"bits": 4, "group_size": 64})


def quantizable(path: str, w) -> bool:
    if any(path.endswith(s) for s in FORCE_KEEP_SUFFIXES):
        return False
    if w.ndim < 2 or w.dtype in (mx.int64, mx.int32, mx.uint32):
        return False
    if w.shape[-1] % 32 != 0:
        return False
    return True


def sanitize_stream(weights: dict, keep_mtp: bool):
    """Name transforms mirroring load.sanitize, LAZY (no eval).

    Strictly preserves ``mtp.pre_fc_norm_*`` and ``linear_attn.norm`` without +1 shift.
    """
    out = {}
    for k, v in weights.items():
        if k.startswith("mtp."):
            if keep_mtp:
                out[k] = v
            continue
        if k.startswith("model.visual."):
            out[k.replace("model.visual.", "visual.")] = v
            continue
        if k.startswith("model.language_model."):
            k = k.replace("model.language_model.", "language_model.")
        m = _SHARD_RE.match(k)
        if m:
            out[f"{m.group(1)}.ngram_embedding.shards.{int(m.group(2))}.weight"] = v
            continue
        if (
            k.endswith("ple.ple_embedding.layer_multipliers")
            or k.endswith("ple.ple_embedding.ngram_heads_offsets")
            or k.endswith("ple.ple_embedding.ngram_heads_vocab_sizes")
        ):
            out[k.replace(".ple_embedding.", ".")] = v
            continue
        if k.endswith("ple.conv1d.weight"):
            out[k.replace("ple.conv1d.weight", "ple.conv1d_weight")] = v.squeeze(1)
            continue
        if k.endswith("linear_attn.conv1d.weight") and v.ndim == 3 and v.shape[-1] != 1:
            out[k] = v.moveaxis(2, 1)
            continue
        if k.endswith("mlp.experts.gate_up_proj") or k.endswith("mlp.experts.gate_up_proj.weight"):
            h = v.shape[1] // 2
            base = k.replace("mlp.experts.gate_up_proj.weight", "mlp.switch_mlp").replace(
                "mlp.experts.gate_up_proj", "mlp.switch_mlp"
            )
            out[base + ".gate_proj.weight"] = v[:, :h, :]
            out[base + ".up_proj.weight"] = v[:, h:, :]
            continue
        if k.endswith("mlp.experts.down_proj") or k.endswith("mlp.experts.down_proj.weight"):
            out[
                k.replace("mlp.experts.down_proj.weight", "mlp.switch_mlp.down_proj.weight").replace(
                    "mlp.experts.down_proj", "mlp.switch_mlp.down_proj.weight"
                )
            ] = v
            continue
        out[k] = v
    for k in list(out):
        # Never +1 shift MTP norms or GDN linear_attn.norm
        if k.startswith("mtp.") or k.endswith("linear_attn.norm.weight"):
            continue
        if any(k.endswith(s) for s in PLUS_ONE_SUFFIXES):
            v = out[k]
            out[k] = (v + 1.0).astype(v.dtype)
    return out


def apply_awq(weights: dict, scales: dict, hc_count: int = 4):
    """Fold AWQ per-channel smoothing scales into mHC norm + consumer linear weights."""

    def scale_in(key, s):
        if key in weights:
            w = weights[key]
            weights[key] = (w * s).astype(w.dtype)

    def tile(s):
        return mx.tile(s, (hc_count,))

    for site, s in scales.items():
        s = s.astype(mx.float32)
        if site == "final":
            base = "language_model.hyper_connection_mixer"
            consumers = ["lm_head.weight"]
        elif site.endswith(".attn"):
            lp = site[: -len(".attn")]
            base = f"{lp}.attn_hyper_connection"
            if f"{lp}.linear_attn.in_proj_qkv.weight" in weights:
                consumers = [f"{lp}.linear_attn.in_proj_{x}.weight" for x in ("qkv", "z", "a", "b")]
            else:
                consumers = [
                    f"{lp}.self_attn.{x}.weight"
                    for x in ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj")
                ]
        elif site.endswith(".mlp"):
            lp = site[: -len(".mlp")]
            base = f"{lp}.mlp_hyper_connection"
            consumers = [
                f"{lp}.mlp.{x}.weight"
                for x in (
                    "gate",
                    "switch_mlp.gate_proj",
                    "switch_mlp.up_proj",
                    "shared_expert.gate_proj",
                    "shared_expert.up_proj",
                    "shared_expert_gate",
                )
            ]
        else:
            raise ValueError(f"unknown AWQ site {site}")
        st = tile(s)
        hn = weights[f"{base}.hc_norm.weight"]
        weights[f"{base}.hc_norm.weight"] = (hn / st).astype(hn.dtype)
        scale_in(f"{base}.input_mix_weight_down.weight", st)
        if f"{base}.block_inject_weight.weight" in weights:
            scale_in(f"{base}.block_inject_weight.weight", st)
        for c in consumers:
            scale_in(c, s)


def refit_quantize(w: mx.array, imatrix: mx.array | None, group_size: int, bits: int):
    """Affine quantize; with an imatrix, use GPU-batched weighted alternating least-squares."""
    if imatrix is None:
        return mx.quantize(w, group_size=group_size, bits=bits)
    from jang_tools.qwen4_exp.affine_mx import refit_quantize_mx

    return refit_quantize_mx(w, imatrix, group_size, bits)


class ShardWriter:
    def __init__(self, out_dir: Path, page_align: int = DEFAULT_PAGE_ALIGN):
        self.out_dir = out_dir
        self.page_align = page_align
        self.buf: dict = {}
        self.buf_bytes = 0
        self.idx = 0
        self.weight_map: dict = {}
        self.total = 0

    def add(self, name: str, arr: mx.array):
        mx.eval(arr)
        nb = arr.nbytes
        self.buf[name] = arr
        self.buf_bytes += nb
        self.total += nb
        if self.buf_bytes >= SHARD_BYTES:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        self.idx += 1
        fname = f"model-{self.idx:05d}.safetensors"
        mx.save_safetensors(str(self.out_dir / fname), self.buf)
        for k in self.buf:
            self.weight_map[k] = fname
        self.buf = {}
        self.buf_bytes = 0
        mx.clear_cache()

    def finish(self):
        self.flush()
        files = sorted(self.out_dir.glob("model-*.safetensors"))
        n = len(files)
        renames = {}
        disk_total = 0
        for i, f in enumerate(files, 1):
            new = f"model-{i:05d}-of-{n:05d}.safetensors"
            dst = self.out_dir / new
            if self.page_align > 0:
                tmp = self.out_dir / f".align-{i:05d}.safetensors"
                rewrite_aligned_safetensors(f, tmp, page_align=self.page_align)
                verify_safetensors_page_alignment(tmp, page_align=self.page_align)
                f.unlink()
                tmp.rename(dst)
            else:
                f.rename(dst)
            renames[f.name] = new
            disk_total += dst.stat().st_size
        wm = {k: renames[v] for k, v in self.weight_map.items()}
        (self.out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": disk_total}, "weight_map": wm}, indent=1)
        )
        return disk_total


def _extract_layer_idx(name: str) -> int:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return 0


def _gate_signs(up_name: str, weights: dict, bit_map: dict, device: torch.device) -> np.ndarray | None:
    """The ``jt_su`` of the gate next to an up projection, or None if there is no such JANGT gate.

    Runtimes rotate the MLP input once, with the gate's signs, for both projections. They are picked again
    from the gate's weight, because the gate itself may belong to another segment.
    """
    prefix, _, leaf = up_name.removesuffix(".weight").rpartition(".")
    if leaf != "up_proj":
        return None
    gate_name = f"{prefix}.gate_proj.weight"
    gate = weights.get(gate_name)
    if gate is None or not quantizable(gate_name, gate):
        return None
    spec = match_spec(gate_name, bit_map)
    if not isinstance(spec, dict) or spec.get("mode") != "jangt":
        return None
    w3 = torch.from_numpy(np.asarray(gate.astype(mx.float32)))
    w3 = w3 if w3.ndim == 3 else w3.unsqueeze(0)
    return _pick_shared_signs(w3, seed=_extract_layer_idx(gate_name), device=device).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description="Convert Qwen4 MoE / Qwen4-Exp checkpoint to JANG / JANGH / JANGHT")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bit-map", required=True)
    ap.add_argument("--awq-scales", default=None)
    ap.add_argument("--imatrix", default=None, help="capture diag.safetensors for weighted refit")
    ap.add_argument("--mtp", action="store_true", help="include mtp.* (unshifted norms, stays in main shards)")
    ap.add_argument("--page-align", type=int, default=DEFAULT_PAGE_ALIGN,
                    help="APFS page alignment in bytes for F_NOCACHE direct IO (default: 16384; 0 disables)")
    ap.add_argument("--device", default="auto", help="PyTorch device for JANGT/JANGH encoding (auto/mps/cuda/cpu)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tensor-start", type=int, default=0)
    ap.add_argument("--tensor-end", type=int, default=0, help="0 = all")
    ap.add_argument("--segment", default=None,
                    help="write into <out>/<segment>/ with a local map.json (merged later by merge_segments)")
    args = ap.parse_args()

    imatrix = mx.load(args.imatrix) if args.imatrix else {}
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        if args.device == "auto"
        else torch.device(args.device)
    )

    def resolve_imatrix(name: str):
        mod = name[: -len(".weight")] if name.endswith(".weight") else name
        if mod + ".diag" in imatrix:
            return imatrix[mod + ".diag"]
        if mod + ".expert_diag" in imatrix:
            ed = imatrix[mod + ".expert_diag"]
            rows = imatrix.get(mod + ".expert_rows")
            if mod.endswith("down_proj"):
                return ed
            w = rows.astype(mx.float32) if rows is not None else mx.ones(ed.shape[0])
            return (ed * w[:, None]).sum(0) / mx.maximum(w.sum(), 1)
        for sib in ("gate_proj", "up_proj"):
            alt = mod.rsplit(".", 1)[0] + f".{sib}.expert_diag"
            if alt in imatrix:
                ed = imatrix[alt]
                rows = imatrix.get(alt.replace("expert_diag", "expert_rows"))
                w = rows.astype(mx.float32) if rows is not None else mx.ones(ed.shape[0])
                return (ed * w[:, None]).sum(0) / mx.maximum(w.sum(), 1)
        return None

    model_dir, out_dir = Path(args.model).expanduser(), Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.segment and not args.dry_run:
        refuse_old_shards(out_dir)
    bit_map = json.loads(Path(args.bit_map).read_text())
    src_cfg = json.loads((model_dir / "config.json").read_text())
    hc_count = int((src_cfg.get("text_config") or src_cfg).get("hc_count", 4))

    weights = {}
    for f in sorted(glob.glob(str(model_dir / "model-*.safetensors"))):
        weights.update(mx.load(f))
    if not weights and (model_dir / "model.safetensors").exists():
        weights.update(mx.load(str(model_dir / "model.safetensors")))
    weights = sanitize_stream(weights, keep_mtp=args.mtp)

    awq_applied = False
    if args.awq_scales:
        raw = mx.load(args.awq_scales)
        apply_awq(weights, raw, hc_count=hc_count)
        awq_applied = True

    seg_dir = out_dir / args.segment if args.segment else out_dir
    seg_dir.mkdir(parents=True, exist_ok=True)
    writer = ShardWriter(seg_dir, page_align=0 if args.segment else args.page_align)
    report: dict = {"quantized": 0, "kept": 0, "bytes_by_spec": {}}
    quant_block: dict = {}
    jangt_rates_used: set[float] = set()
    jangt_outliers: dict[str, int] = {}
    jangh_widths_used: set[int] = set()

    # Order resident tensors first, isolated PLE shards last
    all_items = sorted(weights.items(), key=lambda kv: (1 if ".ple.ngram_embedding." in kv[0] else 0, kv[0]))
    if args.tensor_end:
        items = all_items[args.tensor_start : args.tensor_end]
    elif args.tensor_start:
        items = all_items[args.tensor_start:]
    else:
        items = all_items

    t0 = time.time()
    in_ple_block = False
    resident_bytes = 0
    ple_bytes = 0
    drafter_bytes = 0
    resident_bf16_params = 0

    for i, (name, w) in enumerate(items):
        is_ple = ".ple.ngram_embedding." in name
        is_mtp = name.startswith("mtp.")
        if is_ple and not in_ple_block:
            # Strict shard isolation: flush resident shards before writing SSD PLE shards
            if not args.dry_run:
                writer.flush()
            in_ple_block = True
        if not is_ple and not is_mtp:
            resident_bf16_params += int(w.size)

        prev_bytes = writer.total
        spec = match_spec(name, bit_map)
        if spec == "skip":
            report["skipped"] = report.get("skipped", 0) + 1
            continue
        if spec in ("keep", "fp16") or (isinstance(spec, dict) and spec.get("mode") == "keep") or not quantizable(name, w):
            report["kept"] += 1
            if not args.dry_run:
                writer.add(name, w)
            key = "keep"
        elif isinstance(spec, dict) and spec.get("mode") == "jangt":
            kbits = normalize_rate(spec["kbits"])
            n_out = int(spec.get("max_outliers", 0))
            report["quantized"] += 1
            base = name[: -len(".weight")] if name.endswith(".weight") else name
            if not args.dry_run:
                wt = torch.from_numpy(np.asarray(w.astype(mx.float32)))
                enc = encode_tensor_jangt_torch(
                    wt, kbits=kbits, max_outliers=n_out, seed=_extract_layer_idx(name),
                    signs=_gate_signs(name, weights, bit_map, dev), device=dev
                )
                writer.add(base + ".jt_packed", mx.array(enc["jt_packed"]))
                writer.add(base + ".jt_scale", mx.array(enc["jt_scale"]))
                writer.add(base + ".jt_su", mx.array(enc["jt_su"]))
                writer.add(base + ".jt_ocol", mx.array(enc["jt_ocol"]))
                writer.add(base + ".jt_wout", mx.array(enc["jt_wout"]))
                quant_block[base] = {"mode": "jangt", "kbits": enc["kbits"]}
                jangt_rates_used.add(float(kbits))
                jangt_outliers[base] = int(enc["n_out"])
            key = f"jt{kbits:g}"
        elif isinstance(spec, dict) and spec.get("mode") == "jangtq2":
            bits = int(spec["bits"])
            report["quantized"] += 1
            base = name[: -len(".weight")] if name.endswith(".weight") else name
            if not args.dry_run:
                wt = torch.from_numpy(np.asarray(w.astype(mx.float32)))
                pk, sc, _ = encode_tensor_jangh_torch(wt, bits=bits, device=dev)
                writer.add(base + ".tq2_packed", mx.array(pk))
                writer.add(base + ".tq2_scales", mx.array(sc))
                quant_block[base] = {"mode": "jangtq2", "bits": bits, "rotation": "hadamard32"}
                jangh_widths_used.add(bits)
            key = f"jh{bits}"
        else:
            bits, gs = int(spec["bits"]), int(spec["group_size"])
            report["quantized"] += 1
            base = name[: -len(".weight")] if name.endswith(".weight") else name
            if not args.dry_run:
                im = resolve_imatrix(name)
                wf = w.astype(mx.float32)
                wq, sc, bi = refit_quantize(wf, im, gs, bits)
                writer.add(base + ".weight", wq)
                writer.add(base + ".scales", sc.astype(mx.float16))
                writer.add(base + ".biases", bi.astype(mx.float16))
                quant_block[base] = {"group_size": gs, "bits": bits}
            key = f"{bits}b_gs{gs}"

        added = writer.total - prev_bytes
        report["bytes_by_spec"][key] = report["bytes_by_spec"].get(key, 0) + added
        if is_ple:
            ple_bytes += added
        elif is_mtp:
            drafter_bytes += added
        else:
            resident_bytes += added

        if i % 25 == 0:
            mx.clear_cache()
        if i % 100 == 0:
            print(
                f"{i}/{len(items)} tensors, {writer.total / 2**30:.2f} GiB out, "
                f"{(time.time() - t0) / 60:.1f} min",
                flush=True,
            )

    if args.segment:
        writer.flush()
        # The driver treats map.json as the signal that the segment is complete.
        tmp = seg_dir / "map.json.tmp"
        tmp.write_text(json.dumps({"weight_map": writer.weight_map, "total": writer.total}))
        tmp.replace(seg_dir / "map.json")
        print(f"segment {args.segment}: {writer.total / 2**30:.2f} GiB, {len(writer.weight_map)} entries")
        print(json.dumps(report["bytes_by_spec"], indent=1))
        return

    if not args.dry_run:
        disk_total = writer.finish()
        for f in COPY_ROOT_FILES:
            src = model_dir / f
            if src.exists():
                shutil.copy2(src, out_dir / f)
        compat = model_dir / "tokenizer-compat"
        if compat.is_dir():
            for f in compat.iterdir():
                if f.is_file() and not f.name.startswith("."):
                    shutil.copy2(f, out_dir / f.name)
        copied_sidecars = []
        for sub in SIDECAR_SUBDIRS:
            sdir = model_dir / sub
            if sdir.is_dir():
                ddir = out_dir / sub
                ddir.mkdir(parents=True, exist_ok=True)
                for f in sdir.iterdir():
                    if f.is_file() and not f.name.startswith("."):
                        if f.suffix == ".safetensors" and args.page_align > 0:
                            rewrite_aligned_safetensors(f, ddir / f.name, page_align=args.page_align)
                        else:
                            shutil.copy2(f, ddir / f.name)
                copied_sidecars.append(sub)

        cfg = json.loads((model_dir / "config.json").read_text())
        affine_entries = [v for v in quant_block.values() if "group_size" in v and "bits" in v]
        modal_g = Counter(v["group_size"] for v in affine_entries).most_common(1)[0][0] if affine_entries else 64
        modal_b = Counter(v["bits"] for v in affine_entries).most_common(1)[0][0] if affine_entries else 4
        q_cfg: dict = {"group_size": modal_g, "bits": modal_b}
        q_cfg.update(dict(sorted(quant_block.items())))
        cfg["quantization"] = q_cfg

        if jangt_rates_used:
            all_v1 = all(r in V1_COMPAT_RATES for r in jangt_rates_used)
            cfg["jangt"] = (
                jangt_v1_header(jangt_outliers, L=L_DEFAULT)
                if all_v1
                else jangt_v2_header(tuple(sorted(jangt_rates_used)), L=L_DEFAULT, outlier_columns=jangt_outliers)
            )
        if jangh_widths_used:
            cfg["jangtq"] = jangtq_v2_header(sorted(jangh_widths_used), rotation="hadamard32")

        whole_bpw = resident_bytes * 8.0 / max(resident_bf16_params, 1) if resident_bf16_params else 0.0
        fmt_prefix = (
            "JANGHT" if (jangt_rates_used and jangh_widths_used)
            else ("JANGT" if jangt_rates_used else ("JANGH" if jangh_widths_used else "JANG"))
        )
        jang_meta = {
            "format": "jang_v2",
            "format_name": f"{fmt_prefix}{whole_bpw:.1f}",
            "family": src_cfg.get("model_type", "qwen4_moe"),
            "norm_convention": "runtime_plus1_applied",
            "whole_model_bpw": round(whole_bpw, 4),
            "resident_bytes": resident_bytes,
            "ple_bytes": ple_bytes,
            "drafter_bytes": drafter_bytes,
            "total_disk_bytes": disk_total,
            "page_align": args.page_align,
            "ple_isolated_shards": in_ple_block,
            "sidecars": copied_sidecars,
            "bit_map": bit_map,
            "created": time.strftime("%Y-%m-%d"),
            "quantization": {
                "calibrated": bool(args.imatrix),
                "imatrix": Path(args.imatrix).name if args.imatrix else None,
                "imatrix_refit": bool(args.imatrix),
                "awq_folded": awq_applied,
                "awq_scales": Path(args.awq_scales).name if args.awq_scales else None,
                "hessian_allocation": Path(args.bit_map).name,
                "gptq": False,
            },
        }
        if "jangt" in cfg:
            jang_meta["jangt"] = cfg["jangt"]
        if "jangtq" in cfg:
            jang_meta["jangtq"] = cfg["jangtq"]
        cfg["jang_config"] = jang_meta
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
        (out_dir / "jang_config.json").write_text(json.dumps(jang_meta, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    print(f"total out: {writer.total / 2**30:.2f} GiB in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
