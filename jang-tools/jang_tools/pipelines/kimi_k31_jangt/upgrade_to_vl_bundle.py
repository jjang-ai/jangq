#!/usr/bin/env python3
"""Zero-Requant Atomic Upgrade: Text-Only 94-Shard JANGT Bundle -> Full VL 96-Shard Bundle (`KimiK31ForConditionalGeneration`).

Rewrites ONLY the JSON metadata headers of shards 1..94 to add the `language_model.` prefix (stream-copying
raw quantized tensor payloads byte-for-byte with ZERO re-quantization!), copies untouched BF16 vision shards
95 (`mm_projector.*`) & 96 (`vision_tower.*`), updates `carriers/` backups, emits full VL `config.json` +
`kimi_k3_processor.py` / `kimi_k3_vision_processing.py` / `media_utils.py` / `preprocessor_config.json`,
and rebuilds a single root `model.safetensors.index.json`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


def _rewrite_safetensors_add_prefix(src: Path, dst: Path, prefix: str = "language_model.") -> int:
    """Stream-copy safetensors payload byte-for-byte while prefixing all tensor keys in the JSON header."""
    with src.open("rb") as fin:
        raw_len = fin.read(8)
        assert len(raw_len) == 8
        old_hlen = struct.unpack("<Q", raw_len)[0]
        old_hdr = json.loads(fin.read(old_hlen).decode("utf-8"))

        new_hdr: dict = {}
        for k, v in old_hdr.items():
            if k == "__metadata__":
                new_hdr[k] = v
            else:
                nk = k if k.startswith(prefix) else (prefix + k)
                new_hdr[nk] = v

        hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
        # Pad header with spaces to 8-byte alignment (exact safetensors spec!)
        pad = (-len(hdr_bytes)) % 8
        if pad:
            hdr_bytes += b" " * pad

        tmp = dst.with_suffix(".safetensors.tmp")
        with tmp.open("wb") as fout:
            fout.write(struct.pack("<Q", len(hdr_bytes)))
            fout.write(hdr_bytes)
            shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
        tmp.replace(dst)
    if src != dst and src.exists():
        src.unlink()
    return dst.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", type=Path, required=True)
    ap.add_argument("--source-dir", type=Path, required=True, help="v14b source dir containing shards 95 & 96 + VL config/processor")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    bdir = args.bundle_dir
    sdir = args.source_dir

    # Verify shards 95 & 96 exist in source
    for sn in (95, 96):
        sp = sdir / f"model-{sn:05d}-of-000096.safetensors"
        assert sp.exists(), f"Missing source vision shard: {sp}"

    # 1. Stream-rewrite shards 1..94 -> model-XXXXX-of-00096.safetensors with `language_model.` prefix
    jobs = []
    for sn in range(1, 95):
        src94 = bdir / f"model-{sn:05d}-of-00094.safetensors"
        dst96 = bdir / f"model-{sn:05d}-of-00096.safetensors"
        if dst96.exists() and not src94.exists():
            continue
        assert src94.exists(), f"Missing shard {src94}"
        jobs.append((src94, dst96))

    print(f"[vl-upgrade] rewriting headers of {len(jobs)} shards (zero re-quant, byte-exact payload)...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_rewrite_safetensors_add_prefix, s, d) for s, d in jobs]
        done_b = 0
        for i, fut in enumerate(futs, 1):
            done_b += fut.result()
            if i % 16 == 0 or i == len(futs):
                dt = time.perf_counter() - t0
                print(f"  rewrote {i}/{len(futs)} shards ({done_b/1e9:.1f} GB in {dt:.1f}s, {done_b/1e9/dt:.2f} GB/s)", flush=True)

    # 2. Copy untouched BF16 vision shards 95 (mm_projector) & 96 (vision_tower)
    for sn in (95, 96):
        src_v = sdir / f"model-{sn:05d}-of-000096.safetensors"
        dst_v = bdir / f"model-{sn:05d}-of-00096.safetensors"
        tmp_v = dst_v.with_suffix(".safetensors.tmp")
        shutil.copy2(src_v, tmp_v)
        tmp_v.replace(dst_v)
        print(f"  copied BF16 vision shard {dst_v.name} ({dst_v.stat().st_size/1e9:.3f} GB)", flush=True)

    # 3. Update carriers/ backups with `language_model.` prefix (still inside carriers/ subfolder!)
    cdir = bdir / "carriers"
    if cdir.exists():
        for cf in sorted(cdir.glob("*.safetensors")):
            tensors = {}
            with safe_open(str(cf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    nk = k if k.startswith("language_model.") else ("language_model." + k)
                    tensors[nk] = f.get_tensor(k)
            tmp_c = cf.with_suffix(".safetensors.tmp")
            save_file(tensors, str(tmp_c))
            tmp_c.replace(cf)
            print(f"  updated {cf.name} ({len(tensors)} tensors with language_model. prefix)", flush=True)

    # 4. Emit full VL config.json (`KimiK31ForConditionalGeneration` + vision_config + text_config + quantization_config)
    old_cfg = json.loads((bdir / "config.json").read_text(encoding="utf-8"))
    qcfg = old_cfg.get("quantization_config") or old_cfg.get("text_config", {}).get("quantization_config", {})
    src_cfg = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
    src_cfg["quantization_config"] = qcfg
    if "text_config" in src_cfg:
        src_cfg["text_config"]["quantization_config"] = qcfg
    (bdir / "config.json").write_text(json.dumps(src_cfg, indent=2), encoding="utf-8")

    # 5. Copy VL processor & image/video processing files
    for fn in ("kimi_k3_processor.py", "kimi_k3_vision_processing.py", "media_utils.py", "preprocessor_config.json"):
        sp = sdir / fn
        if sp.exists():
            shutil.copy2(sp, bdir / fn)
            print(f"  copied {fn}", flush=True)

    # 6. Rebuild unified single root model.safetensors.index.json across all 96 shards
    new_wm: dict[str, str] = {}
    total_bytes = 0
    shards96 = sorted(bdir.glob("model-*-of-00096.safetensors"))
    assert len(shards96) == 96, f"Expected 96 shards, found {len(shards96)}"
    for p in shards96:
        total_bytes += p.stat().st_size
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for k in f.keys():
                new_wm[k] = p.name
    (bdir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": new_wm}, indent=2),
        encoding="utf-8",
    )

    # 7. Update jangt_config.json
    jcfg_p = bdir / "jangt_config.json"
    if jcfg_p.exists():
        jcfg = json.loads(jcfg_p.read_text(encoding="utf-8"))
        jcfg["keep_vision"] = True
        jcfg["total_weight_gb"] = round(total_bytes / 1e9, 3)
        jcfg_p.write_text(json.dumps(jcfg, indent=2), encoding="utf-8")

    print(
        f"[vl-upgrade] COMPLETE: 96 VL shards, {len(new_wm):,} tensors, {total_bytes/1e9:.2f} GB in {time.perf_counter()-t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
