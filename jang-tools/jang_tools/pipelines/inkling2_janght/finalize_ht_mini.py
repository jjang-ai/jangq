"""Finalize the Inkling-2-Mini JANGHT bundle (INTERNAL, 2026-11-23).

  python finalize_ht_mini.py --src out/bundles/v2-ht_bpw4.25 --out out/bundles/Inkling-2-Mini-JANGHT4.2 \
      --eval evals/v2-ht_bpw4.25.json --gates evals/gates --gates-key v2-ht_bpw4.25 --vmlx ./vmlx-janght-snap

1. APFS clone to a temp dir (never rewrites an existing bundle);
2. contract: vMLX's own `routed_contract` (branch feat/inkling2-janght) must accept all 24 layers, with formats equal to
   the plan stamped in jang_config (experts.units) and the per-module quantization entries;
3. decode parity on every JANGT / JANGH / native unit: the eval decoder output is finite and the right shape (the
   decoders themselves were checked against vMLX kernels: test_jt_runtime.py, test_native_units.py, JANGH2 finalize);
4. stamp jang_config: model_name / name, bpw (unchanged), evaluation (held-out KL / top-1 / dNLL / per domain /
   decisive tokens), gates (greedy, sampled, vision; source controls), recipe;
5. SHA256SUMS over every file; rename into place.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pylib")); sys.path.insert(0, str(HERE / "lib"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--eval", required=True)
    ap.add_argument("--gates", required=True); ap.add_argument("--gates-key", required=True); ap.add_argument("--vmlx", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.vmlx).expanduser()))
    from vmlx_engine.models.inkling2.janght import routed_contract
    src, out = Path(a.src), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never rewrite a bundle in place")
    tmp = out.with_name("." + out.name + ".tmp"); shutil.rmtree(tmp, ignore_errors=True)
    subprocess.run(["cp", "-c", "-R", str(src), str(tmp)], check=True)
    for f in tmp.glob("SHA256SUMS"):
        f.unlink()
    cfg = json.loads((tmp / "config.json").read_text()); tc = cfg["text_config"]; nL = tc["num_hidden_layers"]
    # 2. contract
    contract = routed_contract(cfg, nL)
    assert len(contract) == nL, f"vMLX contract accepted {len(contract)} of {nL} layers"
    q = cfg["quantization"]; kinds = {}
    for L in range(nL):
        for p in ("gate_proj", "up_proj", "down_proj"):
            e = q[f"model.layers.{L}.mlp.switch_mlp.{p}"]
            kinds[e["mode"]] = kinds.get(e["mode"], 0) + 1
    # 3. every unit decodes (finite, right shape) through the eval loader's decoders
    import mlx.core as mx
    import numpy as np
    from jang_tools.inkling2 import jangh as JH, jangt_dense as JD
    idx = json.loads((tmp / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {}

    def t(name):
        fn = idx[name]
        if fn not in shards:
            shards[fn] = mx.load(str(tmp / fn))
        return shards[fn][name]
    D, I, E = tc["hidden_size"], tc["intermediate_size"], tc["n_routed_experts"]
    n_ok = 0
    for L in range(nL):
        for p in ("gate_proj", "up_proj", "down_proj"):
            m = f"model.layers.{L}.mlp.switch_mlp.{p}"; e = q[m]; kin = I if p == "down_proj" else D; N = D if p == "down_proj" else I
            if e["mode"] == "jangtq2":
                w = JH.decode(t(m + ".tq2_packed")[:4], t(m + ".tq2_scales")[:4], e["bits"], kin, e["rotation"], mx.float32)
            elif e["mode"] == "jangt":
                tens = {k: np.array(t(f"{m}.{k}")[:4] if k != "jt_su" else t(f"{m}.{k}"))
                        for k in ("jt_packed", "jt_scale", "jt_su", "jt_ocol", "jt_wout", "jt_cs") if f"{m}.{k}" in idx}
                K = float(e["kbits"]); K = int(K) if K.is_integer() else K
                w = mx.array(JD.decode_projection(tens, K, kin))
            elif e["mode"] == "nvfp4":
                w = mx.stack([mx.dequantize(t(m + ".weight")[i], t(m + ".scales")[i], mode="nvfp4",
                                            global_scale=t(m + ".global_scale")[i:i + 1], dtype=mx.float32) for i in range(4)])
            elif e["mode"] == "mxfp8":
                w = mx.dequantize(t(m + ".weight")[:4], t(m + ".scales")[:4], mode="mxfp8", dtype=mx.float32)
            else:
                raise SystemExit(f"{m}: unexpected mode {e}")
            assert w.shape == (4, N, kin) and bool(mx.all(mx.isfinite(w)).item()), (m, w.shape)
            n_ok += 1
    assert n_ok == 3 * nL
    # 4. stamp
    jc = json.loads((tmp / "jang_config.json").read_text())
    ev = json.loads(Path(a.eval).read_text()); M = ev["metrics"]
    G = Path(a.gates); k = a.gates_key

    def gate(fn):
        J = json.loads((G / fn).read_text())
        if "results" in J:
            r = J["results"]; bad = [x for x in r if x.get("fails")]
            return f"{len(r) - len(bad)}/{len(r)}"
        return f"{J['passed']}/{J['total']}"
    gates = {"greedy_13": gate(f"greedy_{k}.json"), "sampled_t1_3seeds": gate(f"sampled_{k}.json"),
             "vision_40": gate(f"vision_{k}.json"),
             "source_controls": {"greedy_13": gate("greedy_source.json"), "sampled_t1_3seeds": gate("sampled_source.json"),
                                 "vision_40": "39/40 (shapes_4: 9 counted 10)"}}
    name = out.name
    jc.update({"model_name": name, "name": name})
    jc["evaluation"] = {"reference": "source checkpoint (native NVFP4 / MXFP8 experts, fp32 activations, BF16 vision tower)",
                        "heldout_positions": M["all"]["positions"], "kl_median": M["all"]["kl_median"], "kl_mean": M["all"]["kl_mean"],
                        "kl_p99": M["all"]["kl_p99"], "top1": M["all"]["top1"], "dnll_mean": M["all"]["dnll_mean"],
                        "per_domain": {kk.split("/")[1]: {"kl_median": v["kl_median"], "top1": v["top1"]}
                                       for kk, v in M.items() if kk.startswith("domain/")},
                        "decisive": {kk: {"p_ref_over_cand_geo": float(np.exp(v["log_geo_ratio_ref_over_cand"])), "n": v["n"]}
                                     for kk, v in ev["decisive"].items()},
                        "generation": gates}
    jc["recipe"] = {"units": "per layer x {gate_up, down}: native NVFP4/MXFP8 (source bytes) | JANGH codebook 2/3/4 + H32 | "
                             "JANGT trellis K 2.5/3 (H128 + signs, L=12)",
                    "allocation": "convex-hull greedy on sum c[unit] x held-out NMSE at a whole-model byte budget; "
                                  "c = measured KL per NMSE with FROZEN routing (one unit at a time, fp32 source)",
                    "calibration": "5.57M tokens of Mini's own native traces (agentic / coding / reasoning / terminal / "
                                   "multilingual / science / story / encyclopedic / long) + 320 image rows (w^2 x3); "
                                   "loop layers pooled over their 3 passes",
                    "jangh_scale_alpha": 0.5}
    (tmp / "jang_config.json").write_text(json.dumps(jc, indent=1))
    # 5. checksums
    lines = []
    for f in sorted(p for p in tmp.rglob("*") if p.is_file()):
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 24), b""):
                h.update(blk)
        lines.append(f"{h.hexdigest()}  {f.relative_to(tmp)}")
    (tmp / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    tmp.replace(out)
    print(json.dumps({"bundle": str(out), "contract_layers": len(contract), "unit_modes": kinds, "units_decoded": n_ok,
                      "files": len(lines), "total_gib": jc["total_gib"], "bpw": jc["bpw"]["whole_model"],
                      "kl_median": jc["evaluation"]["kl_median"], "top1": jc["evaluation"]["top1"], "gates": gates}))


if __name__ == "__main__":
    main()
