"""Quantize the R19-u6 DFlash-2 drafter to affine 8-bit g64 for the vmlx-swift loader.

Only Linear weights are packed (the modules DFlash2Loader quantizes when their
`.scales` exist). Codebooks, conv base kernels and norms stay bf16. Scales and
biases are bf16 so the drafter stays on the bf16 kernel path.
"""
import pathlib
import hashlib, json, shutil, sys
from pathlib import Path
import mlx.core as mx

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
GS, BITS = 64, 8
LINEAR_SUFFIXES = ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
                   "gate_proj.weight", "up_proj.weight", "down_proj.weight",
                   "kernel_projection.weight", "hidden_projection.weight")
w = mx.load(str(src / "model.safetensors"))
out, report = {}, {}
for k, v in w.items():
    if (k == "fc.weight" or k.endswith(LINEAR_SUFFIXES)) and v.ndim == 2 and v.shape[-1] % GS == 0:
        q, s, b = mx.quantize(v, group_size=GS, bits=BITS)
        s, b = s.astype(mx.bfloat16), b.astype(mx.bfloat16)
        deq = mx.dequantize(q, s, b, group_size=GS, bits=BITS).astype(mx.float32)
        ref = v.astype(mx.float32)
        rel = (mx.linalg.norm(deq - ref) / mx.linalg.norm(ref)).item()
        base = k[: -len(".weight")]
        out[k], out[base + ".scales"], out[base + ".biases"] = q, s, b
        report[k] = rel
    else:
        out[k] = v
n_linear = len(report)
assert n_linear == 47, n_linear
dst.mkdir(parents=True, exist_ok=True)
mx.save_safetensors(str(dst / "model.safetensors"), out, metadata={"format": "mlx"})
cfg = json.loads((src / "config.json").read_text())
cfg["quantization"] = {"group_size": GS, "bits": BITS, "mode": "affine"}
(dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
shutil.copy(src / "README.md", dst / "README.md")
vals = sorted(report.values())
summary = {"packed": n_linear, "bf16_kept": len(w) - n_linear, "bits": BITS, "group_size": GS,
           "rel_l2_err_mean": sum(vals) / len(vals), "rel_l2_err_max": vals[-1],
           "per_tensor": report, "source_sha256": hashlib.sha256(open(src / "model.safetensors", "rb").read()).hexdigest()}
print(json.dumps({k: v for k, v in summary.items() if k != "per_tensor"}, indent=1))
pathlib.Path(sys.argv[3]).write_text(json.dumps(summary, indent=1))
