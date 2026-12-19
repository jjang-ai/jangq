"""Build a JANGH (jangtq2) bundle of Ling-3.0-tiny: routed experts in the odd-cubic codebook with per-row fp16
scales, Hadamard-32 input rotation and GPTQ (act-order) on the pooled per-layer covariance; everything else
(attention, MLA, KDA, shared experts, dense layer 0, embeddings, lm_head) copied packed from an affine control bundle
built by `jang_tools.ling3.convert` WITHOUT the AWQ fold (so the routed experts see the source norms).

Bundle contract = the routed JANGH one (GLM-5.3 / N0.5): `model.layers.<L>.mlp.switch_mlp.{gate,up,down}_proj.tq2_packed`
(E, N, K*bits/32) u32 and `.tq2_scales` (E, N) f16; `config.jangtq` header with codebooks 2/3/4; per-module
`{"mode": "jangtq2", "bits": b, "rotation": ...}` entries keyed by module path in `config.quantization`.

Usage: ling3_jangh_build.py SRC_BF16 CONTROL_BUNDLE HESS.npz OUT --gu-bits 3 --down-bits 3 [--act-order] [--no-rotate]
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
from jang_tools.ling3.convert import load_source, stack_experts
from jang_tools.ling3.load import load_weights

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("control"); ap.add_argument("hess"); ap.add_argument("out")
ap.add_argument("--gu-bits", type=int, default=3)
ap.add_argument("--down-bits", type=int, default=3)
ap.add_argument("--act-order", action="store_true")
ap.add_argument("--no-rotate", action="store_true")
ap.add_argument("--no-gptq", action="store_true")
ap.add_argument("--damp", type=float, default=0.01)
a = ap.parse_args()
src, ctl, out = Path(a.src), Path(a.control), Path(a.out)
rotate, use_gptq = not a.no_rotate, not a.no_gptq
rotation = "hadamard32" if rotate else "none"
out.mkdir(parents=True, exist_ok=True)
for f in os.listdir(out):
    if f.endswith(".safetensors") or f == "model.safetensors.index.json":
        (out / f).unlink()

# ---- control: everything except the routed experts, as packed
cw = load_weights(ctl)                                        # the ling3 converter writes one model.safetensors, no index
ccfg = json.loads((ctl / "config.json").read_text())
cplan = ccfg["quantization"]["per_tensor"]
tensors = {k: v for k, v in cw.items() if ".mlp.switch_mlp." not in k}
plan = {k: v for k, v in cplan.items() if ".mlp.switch_mlp." not in k}
assert any(".mlp.switch_mlp." in k for k in cw), "control has no routed experts"
del cw

# ---- source experts
sw, scfg = load_source(src)
sw = stack_experts({k: v for k, v in sw.items() if ".mlp.experts." in k})
hess = np.load(a.hess)
n_layers = scfg["num_hidden_layers"]
moe_layers = sorted({int(k.split(".")[2]) for k in sw})
print(f"routed layers: {moe_layers}", flush=True)

def jangh_pack(W, H, bits, U=None):
    """W (E, N, K) f32, H (1, K, K) f32 in the source basis -> packed (E, N, K*bits/32), scales (E, N) f16, rel err."""
    Wr = h32(W) if rotate else W
    Hr = h32_both(H) if rotate else H
    perm = None
    if a.act_order and use_gptq:
        perm = mx.argsort(-mx.diagonal(Hr[0]))
        inv = mx.argsort(perm)
        Wr, Hr, U = Wr[..., perm], Hr[:, perm][:, :, perm], None
    if use_gptq:
        Q, s = gptq_encode(Wr, Hr, bits, damp=a.damp, U=U)
    else:
        Q, s = encode(Wr, bits)
    deq = dequant(Q, s, bits)
    E_ = deq - Wr
    err = float(mx.sum(mx.matmul(E_, Hr) * E_) / mx.maximum(mx.sum(mx.matmul(Wr, Hr) * Wr), 1e-20))
    if perm is not None:
        Q = Q[..., inv]
    Q = mx.array(np.asarray(Q).astype(np.uint8))              # materialize before packing (MLX act-order trap)
    packed = pack_bitstream(Q, bits)
    mx.eval(packed, s)
    return packed, s.astype(mx.float16), err

report = {"gu_bits": a.gu_bits, "down_bits": a.down_bits, "rotation": rotation, "gptq": use_gptq,
          "act_order": a.act_order, "damp": a.damp, "per_layer": {}}
t0 = time.time()
for L in moe_layers:
    p = f"model.layers.{L}.mlp.switch_mlp"
    Hg = mx.array(hess[f"{p}.gate_proj"].astype(np.float32))[None]
    Hd = mx.array(hess[f"{p}.down_proj"].astype(np.float32))[None]
    errs = {}
    Ug = _hinv_upper(h32_both(Hg) if rotate else Hg, a.damp) if (use_gptq and not a.act_order) else None
    for proj, H, U, bits in (("gate_proj", Hg, Ug, a.gu_bits), ("up_proj", Hg, Ug, a.gu_bits), ("down_proj", Hd, None, a.down_bits)):
        W = sw[f"{p}.{proj}.weight"].astype(mx.float32)          # (E, N, K)
        packed, s, err = jangh_pack(W, H, bits, U)
        tensors[f"{p}.{proj}.tq2_packed"] = packed
        tensors[f"{p}.{proj}.tq2_scales"] = s
        plan[f"{p}.{proj}"] = {"mode": "jangtq2", "bits": bits, "rotation": rotation}
        errs[proj] = err
        del W
    mx.clear_cache()
    report["per_layer"][L] = errs
    print(f"[L{L:2d}] relerr gate {errs['gate_proj']:.3e} up {errs['up_proj']:.3e} down {errs['down_proj']:.3e}  {time.time()-t0:.0f}s", flush=True)
del sw, hess

# ---- write
shard = "model-00001-of-00001.safetensors"
mx.save_safetensors(str(out / shard), tensors, metadata={"format": "mlx"})
rewrite_aligned_safetensors(out / shard)
mis = verify_safetensors_alignment(out / shard)[1]
pathlib.Path(out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": sum(v.nbytes for v in tensors.values())},
           "weight_map": {k: shard for k in tensors}}, indent=1))
books = {}
for b in (2, 3, 4):
    al, be = cubic_params(b)
    books[str(b)] = {"alpha": al, "beta": be, "levels": [float(x) for x in codebook(b)]}
header = {"version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16", "rotation": rotation,
          "codebook_family": "odd-cubic", "codebooks": books}
cfg = dict(ccfg)
q = dict(ccfg["quantization"]); q["per_tensor"] = plan
for k, v in plan.items():
    if v.get("mode") == "jangtq2":
        q[k] = v                                                # routed entries also at top level (JANGH contract)
cfg["quantization"] = q
cfg["jangtq"] = header
pathlib.Path(out / "config.json").write_text(json.dumps(cfg, indent=2))
jc = json.loads((ctl / "jang_config.json").read_text()) if (ctl / "jang_config.json").exists() else {}
summary = jc.pop("quantization", {})
jc.update({"format": "jangtq2", "format_version": 2, "format_name": "JANGH", "jangtq": header,
           "profile": f"JANGH_{a.gu_bits}{a.down_bits}",
           "quantization_summary": {**summary, "routed_experts": {"format": "jangtq2", "gate_up_bits": a.gu_bits,
                                    "down_bits": a.down_bits, "rotation": rotation, "gptq": use_gptq, "act_order": a.act_order,
                                    "hessian": "pooled per layer over 128 experts, 403k tokens corpus_v3"}}})
pathlib.Path(out / "jang_config.json").write_text(json.dumps(jc, indent=2))
for f in os.listdir(ctl):
    if not f.endswith(".safetensors") and f not in ("config.json", "jang_config.json", "model.safetensors.index.json", "README.md"):
        shutil.copy(ctl / f, out / f)
pathlib.Path(out / "jangh_build_report.json").write_text(json.dumps(report, indent=1))
size = sum(v.nbytes for v in tensors.values())
print(f"done {time.time()-t0:.0f}s  {size/2**30:.3f} GiB ({size/1e9:.3f} GB)  misaligned={mis}", flush=True)
