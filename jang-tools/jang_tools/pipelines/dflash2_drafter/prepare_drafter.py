"""Prepare a local-only Ornith DFlash2 q8 draft; never uploads or edits targets."""
import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx

REV = "a5ed7396f5f9e5b1abf7ff50b7899a3186961432"
SOURCE_SHA = "448fed97ee07d1bd2ab2550231ceeb6272f7c846903bac46060757757227b05f"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    assert digest(args.source / "model.safetensors") == SOURCE_SHA
    args.output.mkdir(parents=True, exist_ok=False)
    source = mx.load(str(args.source / "model.safetensors"))
    config = json.loads((args.source / "config.json").read_text())
    output, reports = {}, []
    # Preserve selector/codebooks, norms, and convolution base kernels exactly.
    # These small/sensitive components do not need another quantization step.
    modes = [("affine8_g32_f16", "affine", 32, mx.float16),
             ("affine8_g64_bf16", "affine", 64, mx.bfloat16),
             ("mxfp8_g32", "mxfp8", 32, mx.bfloat16)]
    for name, original in sorted(source.items()):
        if not (name.endswith(".weight") and original.ndim == 2
                and not name.startswith("candidate_selector.")):
            output[name] = original
            continue
        row = {"tensor": name, "shape": list(original.shape), "modes": {}}
        reference = original.astype(mx.float32)
        energy = mx.sum(reference * reference).item()
        absolute = mx.sum(mx.abs(reference)).item()
        for label, mode, group, dtype in modes:
            packed = mx.quantize(original.astype(dtype), group_size=group, bits=8, mode=mode)
            restored = mx.dequantize(*packed, group_size=group, bits=8, mode=mode).astype(mx.float32)
            delta = restored - reference
            stats = {"squared_error": mx.sum(delta * delta).item(),
                     "absolute_error": mx.sum(mx.abs(delta)).item(),
                     "max_abs_error": mx.max(mx.abs(delta)).item(),
                     "source_energy": energy, "source_absolute": absolute,
                     "elements": original.size}
            stats["relative_rmse"] = (stats["squared_error"] / energy) ** .5
            stats["relative_l1"] = stats["absolute_error"] / absolute
            row["modes"][label] = stats
            if label == "affine8_g32_f16":
                prefix = name[:-7]
                output[name], output[prefix + ".scales"], output[prefix + ".biases"] = packed
                mx.eval(*packed)
        reports.append(row)
        print(name, {k: round(v["relative_rmse"], 6) for k, v in row["modes"].items()}, flush=True)
        mx.clear_cache()
    config["quantization"] = {"mode": "affine", "bits": 8, "group_size": 32}
    config["quantization_config"] = dict(config["quantization"])
    config["dtype"] = "bfloat16"
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    mx.save_safetensors(str(args.output / "model.safetensors"), output,
                        metadata={"format": "mlx", "source_revision": REV})
    # Reload storage; check packed widths against source and retained bytes exactly.
    saved = mx.load(str(args.output / "model.safetensors"))
    assert set(saved) == set(output)
    for name, expected in output.items():
        assert saved[name].shape == expected.shape and saved[name].dtype == expected.dtype
        assert mx.array_equal(saved[name], expected).item(), name
    totals = {}
    for label, _, _, _ in modes:
        se = sum(r["modes"][label]["squared_error"] for r in reports)
        en = sum(r["modes"][label]["source_energy"] for r in reports)
        ae = sum(r["modes"][label]["absolute_error"] for r in reports)
        ab = sum(r["modes"][label]["source_absolute"] for r in reports)
        totals[label] = {"relative_rmse": (se / en) ** .5, "relative_l1": ae / ab}
    manifest = {"source": "incoai/Ornith-1.5-122B-DFlash2", "revision": REV,
                "source_sha256": SOURCE_SHA, "mlx_version": mx.__version__,
                "selected": "affine8_g32_f16", "quantized_modules": len(reports),
                "retained": [n for n in source if n not in {r['tensor'] for r in reports}],
                "weight_bytes": (args.output / "model.safetensors").stat().st_size,
                "weight_sha256": digest(args.output / "model.safetensors"),
                "totals": totals, "per_tensor": reports,
                "runtime_generation": "NOT RUN", "upload": "NOT AUTHORIZED"}
    (args.output / "conversion-report.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"weight_bytes": manifest["weight_bytes"], "totals": totals}, indent=2))


if __name__ == "__main__":
    main()
