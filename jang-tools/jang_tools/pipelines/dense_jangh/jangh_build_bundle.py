"""Build a real dense-JANGH bundle of Raptor (Spark-X2.5) from the bf16 source + an affine control bundle.

  attention / tied embedding / input_layernorm / g_proj / model.norm : the control bundle's tensors, as packed
                                                                        (affine, AWQ-folded) — copied verbatim
  post_attention_layernorm                                            : bf16 from the SOURCE (no ffn fold: JANGH
                                                                        rotation replaces AWQ on the MLP input)
  mlp.{gate,up,down}_proj                                             : JANGH — odd-cubic codebook, per-row fp16
                                                                        scale, H32 input rotation, GPTQ on the
                                                                        captured E[xx^T] in the rotated basis
Output layout = routed JANGH contract with one expert: `<path>.tq2_packed` (1, N, K*bits/32) u32 and
`<path>.tq2_scales` (1, N) f16; config.json carries `jangtq` (version 2 header + codebooks) and per-module
`{"mode": "jangtq2", "bits": b, "rotation": ...}` entries; jang_config.json carries `format: jangtq2`.

Usage: jangh_build_bundle.py SRC_BF16 CONTROL_BUNDLE HESSIANS OUT_DIR --bits 4 [--no-rotate] [--no-gptq] [--damp 0.01]
"""
import pathlib
import argparse, json, os, shutil, sys, time
from pathlib import Path
import mlx.core as mx
import numpy as np

sys.path.insert(0, "/path/to/naive-n05-jangh-handoff-2026-09-28")
sys.path.insert(0, "/path/to/jang-tools")
from jangtq2.format import h32, h32_both, codebook, cubic_params, pack_bitstream
from jangtq2.encode import encode, dequant
from jangtq2.gptq import gptq_encode, _hinv_upper
from jang_tools.format.aligned_safetensors import rewrite_aligned_safetensors, verify_safetensors_alignment

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("control"); ap.add_argument("hess"); ap.add_argument("out")
ap.add_argument("--bits", type=int, default=4, help="gate/up bits")
ap.add_argument("--down-bits", type=int, default=None, help="down_proj bits (default = --bits)")
ap.add_argument("--act-order", action="store_true", help="GPTQ act-order: quantize columns by descending diag(H)")
ap.add_argument("--no-rotate", action="store_true")
ap.add_argument("--no-gptq", action="store_true")
ap.add_argument("--damp", type=float, default=0.01)
a = ap.parse_args()
src, ctl, out = Path(a.src), Path(a.control), Path(a.out)
rotate, use_gptq = not a.no_rotate, not a.no_gptq
down_bits = a.down_bits or a.bits
rotation = "hadamard32" if rotate else "none"

def load_dir(d):
    w = {}
    idx = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    for f in sorted(set(idx.values())):
        w.update(mx.load(str(d / f)))
    return w

out.mkdir(parents=True, exist_ok=True)
for stale in [f for f in os.listdir(out) if f.endswith(".safetensors") or f == "model.safetensors.index.json"]:
    (out / stale).unlink()
ccfg = json.loads((ctl / "config.json").read_text())
cjang = json.loads((ctl / "jang_config.json").read_text())
cw = load_dir(ctl)
sw = load_dir(src)
hess = mx.load(a.hess)
n_layers = ccfg["num_hidden_layers"]

tensors, quant = {}, {}
for k, v in cw.items():
    if ".mlp." in k or "post_attention_layernorm" in k:
        continue
    tensors[k] = v
for path, spec in ccfg["quantization"].items():
    if not isinstance(spec, dict):
        quant[path] = spec                                  # top-level group_size / bits / mode (mlx_lm needs them)
    elif ".mlp." not in path:
        quant[path] = spec

def jangh_pack(W, H, U=None, bits=None):
    bits = bits or a.bits
    Wr = h32(W) if rotate else W
    perm = None
    if a.act_order and use_gptq:
        # act-order: quantize the most activated columns first; codes are stored back in the original order
        perm = mx.argsort(-mx.diagonal(H[0]))
        inv = mx.argsort(perm)
        Wr = Wr[..., perm]
        H = H[:, perm][:, :, perm]
        U = None                                              # the factor must match the permuted H
    if use_gptq:
        Q, s = gptq_encode(Wr, H, bits, damp=a.damp, U=U)
    else:
        Q, s = encode(Wr, bits)
    deq = dequant(Q, s, bits)                           # fp16-stored scale, exactly the runtime's value
    # H here is in the same basis as Wr (rotated when `rotate`), so measure the error in that basis too
    E = deq - Wr
    err = float(mx.sum(mx.matmul(E, H) * E) / mx.maximum(mx.sum(mx.matmul(Wr, H) * Wr), 1e-20))
    if perm is not None:
        Q, deq = Q[..., inv], deq[..., inv]
    # Materialize the (possibly gathered) codes before the bit-packing graph: packing a lazy gather of uint8
    # codes segfaulted inside MLX on the act-order path; a numpy round-trip gives a plain contiguous array.
    Q = mx.array(np.asarray(Q).astype(np.uint8))
    packed = pack_bitstream(Q, bits)
    mx.eval(packed, s)
    return packed, s.astype(mx.float16), err

report = {"bits": a.bits, "rotation": rotation, "gptq": use_gptq, "damp": a.damp, "per_layer": {}}
t0 = time.time()
for L in range(n_layers):
    p = f"model.layers.{L}"
    tensors[f"{p}.post_attention_layernorm.weight"] = sw[f"{p}.post_attention_layernorm.weight"]
    Hg = hess[f"layers.{L}.ffn_in.H"].astype(mx.float32)[None]
    Hd = hess[f"layers.{L}.down_in.H"].astype(mx.float32)[None]
    if rotate:
        Hg, Hd = h32_both(Hg), h32_both(Hd)
    Ug = _hinv_upper(Hg, a.damp) if use_gptq else None
    Wgu = mx.stack([sw[f"{p}.mlp.gate_proj.weight"].astype(mx.float32), sw[f"{p}.mlp.up_proj.weight"].astype(mx.float32)])
    packed, s, e_gu = jangh_pack(Wgu, Hg, Ug)
    for i, name in enumerate(("gate_proj", "up_proj")):
        tensors[f"{p}.mlp.{name}.tq2_packed"] = packed[i][None]
        tensors[f"{p}.mlp.{name}.tq2_scales"] = s[i][None]
        quant[f"{p}.mlp.{name}"] = {"mode": "jangtq2", "bits": a.bits, "rotation": rotation}
    Wd = sw[f"{p}.mlp.down_proj.weight"].astype(mx.float32)[None]
    Ud = _hinv_upper(Hd, a.damp) if use_gptq else None
    packed, s, e_d = jangh_pack(Wd, Hd, Ud, bits=down_bits)
    tensors[f"{p}.mlp.down_proj.tq2_packed"] = packed
    tensors[f"{p}.mlp.down_proj.tq2_scales"] = s
    quant[f"{p}.mlp.down_proj"] = {"mode": "jangtq2", "bits": down_bits, "rotation": rotation}
    mx.eval([tensors[f"{p}.mlp.{n}.{t}"] for n in ("gate_proj", "up_proj", "down_proj") for t in ("tq2_packed", "tq2_scales")])
    del Hg, Hd, Ug, Ud
    mx.clear_cache()
    report["per_layer"][L] = {"gate_up_rel_err_H": e_gu, "down_rel_err_H": e_d}
    print(f"[{L+1}/{n_layers}] gate/up relerr {e_gu:.3e}  down {e_d:.3e}  {time.time()-t0:.0f}s", flush=True)

# ---- write (the output directory was prepared before any MLX work; free the big inputs first)
del sw, cw, hess
mx.clear_cache()
shard = "model-00001-of-00001.safetensors"
mx.save_safetensors(str(out / shard), tensors, metadata={"format": "mlx"})
rewrite_aligned_safetensors(out / shard)
mis_n = verify_safetensors_alignment(out / shard)[1]
pathlib.Path(out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": sum(v.nbytes for v in tensors.values())},
           "weight_map": {k: shard for k in tensors}}, indent=1))

books = {}
for b in sorted({a.bits, down_bits} | {int(s["bits"]) for s in quant.values() if isinstance(s, dict) and s.get("mode") == "jangtq2"}):
    al, be = cubic_params(b)
    books[str(b)] = {"alpha": al, "beta": be, "levels": [float(x) for x in codebook(b)]}
header = {"version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16", "rotation": rotation,
          "codebook_family": "odd-cubic", "codebooks": books}
cfg = dict(ccfg)
cfg["quantization"] = quant
cfg["quantization_config"] = quant
cfg["jangtq"] = header
pathlib.Path(out / "config.json").write_text(json.dumps(cfg, indent=2))
jc = dict(cjang)
jc["format"] = "jangtq2"; jc["format_version"] = 2; jc["format_name"] = "JANGH"
jc["jangtq"] = header
jc["profile"] = f"JANGH_{a.bits}M" if down_bits == a.bits else f"JANGH_{a.bits}{down_bits}M"
# The Swift JANGH partition refuses a sidecar that carries a quantization plan (single owner = config.json),
# so the descriptive block moves to `quantization_summary`.
summary = jc.pop("quantization", {})
jc["quantization_summary"] = {**summary, "mlp_format": "jangtq2", "mlp_bits": a.bits, "mlp_rotation": rotation,
                      "mlp_gptq": use_gptq, "mlp_act_order": a.act_order, "awq": {**summary.get("awq", {}),
                      "note": "attention fold (input_layernorm -> q_k_v_proj + g_proj) kept from the affine build; "
                              "no ffn fold: the MLP input is Hadamard-32 rotated instead"}}
pathlib.Path(out / "jang_config.json").write_text(json.dumps(jc, indent=2))
for f in ("chat_template.jinja", "generation_config.json", "merges.txt", "special_tokens_map.json",
          "tokenizer_config.json", "tokenizer.json", "vocab.json", "LICENSE"):
    if (ctl / f).exists():
        shutil.copy(ctl / f, out / f)
pathlib.Path(out / "jangh_build_report.json").write_text(json.dumps(report, indent=1))
size = sum(v.nbytes for v in tensors.values())
gu = [v["gate_up_rel_err_H"] for v in report["per_layer"].values()]; dn = [v["down_rel_err_H"] for v in report["per_layer"].values()]
print(f"done {time.time()-t0:.0f}s  {size/2**30:.3f} GiB  misaligned={mis_n}  mean relerr gate/up {np.mean(gu):.3e}  down {np.mean(dn):.3e}")
