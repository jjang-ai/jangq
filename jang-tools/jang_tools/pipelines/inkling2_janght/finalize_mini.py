"""Finalize Inkling-2-Mini-JANGH2 (INTERNAL, 2026-11-21) from the alloc alpha-0.5 bundle.

  python finalize_mini.py --src out/bundles/Inkling-2-Mini-JANGH2-alloc-g05 --out out/bundles/Inkling-2-Mini-JANGH2

1. copy (APFS clone) to a temp dir; stamp jang_config.json: scale_correction + evaluation summary;
2. vMLX contract: contract.validate_format + projection_contract must accept 24 complete stacks with the plan's widths;
3. decode parity on EVERY expert tensor: vMLX's own decoder (format.unpack_bitstream / dequant_rows / h32) vs
   jang_tools.inkling2.jangh.decode (the eval path) — bit-identical;
4. SHA256SUMS over every file; rename into place (never rewrites an existing bundle).
"""
from __future__ import annotations
import os

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent / "pylib")); sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(os.environ.get("VMLX_ROOT", "."))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--evals", required=True); ap.add_argument("--tok", required=True)
    a = ap.parse_args()
    from vmlx_engine.jangh import contract as C, format as F
    from jang_tools.inkling2 import jangh as JH
    src, out = Path(a.src), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never rewrite a bundle in place")
    tmp = out.with_name("." + out.name + ".tmp"); shutil.rmtree(tmp, ignore_errors=True)
    subprocess.run(["cp", "-c", "-R", str(src), str(tmp)], check=True)
    for f in tmp.glob("SHA256SUMS"):
        f.unlink()
    cfg = json.loads((tmp / "config.json").read_text())
    tc = cfg["text_config"]; quant = cfg["quantization"]
    # 2. contract
    stacks = C.projection_contract(cfg)
    assert len(stacks) == tc["num_hidden_layers"], f"contract accepted {len(stacks)} stacks"
    for path, e in quant.items():
        if e.get("mode") == "jangtq2":
            stack, proj = C.canonical_path(path).rsplit(".", 1)
            assert stacks[stack][proj] == {"bits": e["bits"], "rotation": e["rotation"]}, path
    # 3. decode parity, every expert tensor
    idx = json.loads((tmp / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {}
    n_checked = 0
    for path, e in sorted(quant.items()):
        if e.get("mode") != "jangtq2":
            continue
        fp, fs = idx[path + ".tq2_packed"], idx[path + ".tq2_scales"]
        for fn in (fp, fs):
            if fn not in shards:
                shards[fn] = mx.load(str(tmp / fn))
        P, S = shards[fp][path + ".tq2_packed"], shards[fs][path + ".tq2_scales"]
        K = P.shape[-1] * 32 // e["bits"]
        vm = F.h32(F.dequant_rows(F.unpack_bitstream(P, e["bits"], K), S, e["bits"]))
        ours = JH.decode(P, S, e["bits"], K, e["rotation"], mx.float32)
        assert vm.shape == ours.shape and mx.array_equal(vm.astype(mx.float32), ours).item(), f"decode mismatch {path}"
        n_checked += 1
    assert n_checked == 3 * tc["num_hidden_layers"], n_checked
    # 1. stamp
    jc = json.loads((tmp / "jang_config.json").read_text())
    ev = Path(a.evals)
    m = json.loads((ev / "alloc-g05.json").read_text())
    import gen_smoke_mini as GS, render_ink2 as R
    tok = R.load(a.tok); T = tok._ink2_ids; names = {t["function"]["name"] for t in GS.TOOLS}
    byid = {p["id"]: p for p in GS.PROMPTS}

    def gate(fn):  # re-apply the CURRENT checks to stored generations; fail closed
        res = json.loads((ev / fn).read_text())["results"]
        assert res, f"{fn}: no results"
        bad = {r["id"] + "/" + str(r.get("seed", 0)) for r in res
               if GS.check(byid[r["id"]], r.get("gen_ids") or R.ids_of(tok, r["output"]), r["output"], T, names, 3000)[0]}
        return f"{len(res) - len(bad)}/{len(res)}", bad
    g, gbad = gate("gen_alloc-g05.json"); gt, gtbad = gate("gen_t1_alloc-g05.json")
    assert not gbad and not gtbad, (gbad, gtbad)
    jc["scale_correction"] = {"alpha": 0.5, "kind": "fp16 row scale x f^alpha, f = weight-space unit gain <w,w>/<w,q> per row "
                              "(clipped [0.5, 2]); codes unchanged", "chosen_by": "A/B alpha 0 / 0.5 / 1 on held-out KL + generation"}
    jc["evaluation"] = {"heldout_positions": m["metrics"]["all"]["positions"],
                        "kl_median": m["metrics"]["all"]["kl_median"], "top1": m["metrics"]["all"]["top1"],
                        "dnll_mean": m["metrics"]["all"]["dnll_mean"],
                        "generation_greedy_13": g, "generation_temp1_3seeds": gt}
    (tmp / "jang_config.json").write_text(json.dumps(jc, indent=1))
    # 4. checksums
    lines = []
    for f in sorted(p for p in tmp.rglob("*") if p.is_file()):
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 24), b""):
                h.update(blk)
        lines.append(f"{h.hexdigest()}  {f.relative_to(tmp)}")
    (tmp / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    tmp.replace(out)
    print(json.dumps({"bundle": str(out), "contract_stacks": len(stacks), "decode_parity_tensors": n_checked,
                      "files": len(lines), "total_gib": jc["total_gib"], "kl_median": jc["evaluation"]["kl_median"]}))


if __name__ == "__main__":
    main()
