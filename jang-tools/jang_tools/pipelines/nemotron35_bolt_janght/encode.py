"""JANGT encoder for Nemotron-3.5-Bolt routed experts (INTERNAL, 2026-10-15; port of mimot.encode <- glmt.encode).
MLX_ENABLE_TF32=0, JANGT_HB=128, JANGT_L=12. Source rows = the BF16 release (the QAD teacher).
Bolt experts are gate-less relu2 in the 1024 latent: unit "L:gate_up" = fc1 (HF up_proj) ALONE, "L:down" = fc2.

Same recipe and output format as jang_tools.jangt.moe_encode (N0.5 B93/B97): per-layer signs, layer-wide gate/up outlier
columns, per-expert down outlier columns + column-RMS scaling + LS column refit, JANGH Hessian recipe (pooled shrinkage,
m_min per layer from glmt.curves), batched block-LDL trellis encode, Hessian-weighted unit-gain row refit.
Kept from the GLM port:
  * --wgain (default ON): after the encoder's own refit, every row's scale is multiplied by the WEIGHT-SPACE unit gain
    so that <w, q> = <w, w> for the row AS THE RUNTIME DECODES IT (trellis part x row scale [x column scales] + exact
    fp16 outlier columns, which the row scale does not touch): f = (<w,w> - <w_o,q_o>) / <w_m,q_m>, clipped [0.5, 2].
    Why: GLM-5.3's long-reasoning </think> close survived ONLY the weight-space unit gain (r2, 2026-09-29); the
    activation-weighted gain (r3) and MSE scales never closed.
  * --expert-k / --plan formats come from glmt.allocate ({"L:gate_up": "jt2.5", "L:down": "jh3", ...}): only JANGT units
    of the listed layers are encoded here (JANGH units: glmt.encode_jh / r2 reuse).
Output (per layer, packed only): <out>/L##.safetensors with backbone.layers.L.mixer.switch_mlp.{fc1,fc2}.jt_* (ragged layout:
jt_packed flat, jt_off, jt_kbits, jt_scale, jt_su, jt_ocol, jt_wout, down jt_cs) + <out>/L##.json report.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import numpy as np

from jang_tools.jangt import minitest as MT
from jang_tools.jangt import moe_encode as ME


def wgain_runtime(W: np.ndarray, enc: dict, kin: int, cs: np.ndarray | None) -> np.ndarray:
    """Per-row weight-space unit gain for the row as decoded at runtime: main = trellis x scale (x cs), outliers exact."""
    A = ME.dequant(enc, kin)                                    # original basis, outlier columns restored (unscaled)
    if cs is not None:
        A = A * cs[None, :]                                     # cs == 1 at outlier columns (col_rms_scales / col_refit)
    oc = np.asarray(enc["out_cols"], dtype=np.int64)
    Wm, Am = W.copy(), A.copy()
    if len(oc):
        Wm[:, oc] = 0.0; Am[:, oc] = 0.0
    ww = np.sum(W * W, 1); wo_qo = np.sum(W[:, oc] * A[:, oc], 1) if len(oc) else 0.0
    wq = np.sum(Wm * Am, 1)
    f = np.where(wq > 0, (ww - wo_qo) / np.maximum(wq, 1e-30), 1.0)
    return np.clip(f, 0.5, 2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--hess-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--curves", required=True, help="glmt.curves json (m_min per layer)")
    ap.add_argument("--plan", required=True, help="glmt.allocate json + --plan-key, or a flat {'L:gate_up': fmt} json")
    ap.add_argument("--plan-key", default=None)
    ap.add_argument("--layers", default="all"); ap.add_argument("--experts", default="all")
    ap.add_argument("--block-gu", type=int, default=32); ap.add_argument("--block-dn", type=int, default=16)
    ap.add_argument("--no-wgain", action="store_true")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0", "run with MLX_ENABLE_TF32=0"
    assert MT.HB == 128 and MT.LBITS == 12, "JANGT v1: JANGT_HB=128 JANGT_L=12"
    mx.set_cache_limit(2 * 2 ** 30)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "jangh"))
    from n05.hess_cpu import HessStore
    from n05.recipe import hessian, TAU
    from boltt.model import SourceIndex
    from boltt.curves import expert_dense
    SI = SourceIndex(a.src)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    C = json.loads(Path(a.curves).read_text())
    P = json.loads(Path(a.plan).read_text()); fm = P[a.plan_key]["formats"] if a.plan_key else P
    jt = {}
    for k, f in fm.items():
        L, grp = k.split(":")
        if f.startswith("jt"):
            kk = float(f[2:]); jt.setdefault(int(L), {})["gu" if grp == "gate_up" else "dn"] = int(kk) if kk.is_integer() else kk
    layers = sorted(jt) if a.layers == "all" else [int(x) for x in a.layers.split(",") if int(x) in jt]
    print(f"JANGT units: {sum(len(v) for v in jt.values())} in {len(jt)} layers; encoding layers {layers}; wgain={'off' if a.no_wgain else 'ON'}", flush=True)
    for L in layers:
        dst = out / f"L{L:02d}.safetensors"
        if dst.exists():
            print(f"L{L}: exists, skip", flush=True); continue
        t0 = time.time(); units = jt[L]; mm = C[str(L)]["m_min"]
        hf = str(Path(a.hess_dir) / f"L{L:02d}.safetensors")
        HS = {w: HessStore(hf, w) for w in ("gu", "dn")}
        pooled = {w: HS[w].pooled() for w in HS}
        E = HS["gu"].E
        ex = list(range(E)) if a.experts == "all" else list(range(int(a.experts.split("-")[0]), int(a.experts.split("-")[1]) + 1))
        rng = np.random.default_rng(10_000 + L)
        su = {"gu": rng.choice([-1.0, 1.0], HS["gu"].n).astype(np.float32), "dn": rng.choice([-1.0, 1.0], HS["dn"].n).astype(np.float32)}
        cols_gu = ME.layer_outlier_cols(HS["gu"].mean, HS["gu"].wsum, pooled["gu"])
        do_gu, do_dn = "gu" in units, "dn" in units
        print(f"L{L}: E={E} units {units} m_min {mm} fc1 outlier columns {cols_gu.tolist()}  pooled {time.time()-t0:.0f}s", flush=True)
        dense = lambda proj, ex_: expert_dense(SI, L, proj, ex_)
        # fc2 rows are needed inside the Hessian worker threads (column-RMS scales): load them HERE, on the main thread —
        # MLX arrays touched from a worker thread fail with "no Stream(cpu, 1) in current thread" (MiMo DFlash trap)
        Wdn = dict(zip(ex, dense("down", ex))) if "dn" in units else {}
        res = {p: {"packed": [], "scale": [], "ocol": [], "wout": [], "k": [], "cs": [], "wg": []} for p in ("up", "down")}
        rep = {"layer": L, "units": units, "m_min": mm, "wgain": not a.no_wgain, "outlier_cols_gu": cols_gu.tolist(),
               "block_gu": a.block_gu, "block_dn": a.block_dn, "row_refit": "unit-gain H" + ("" if a.no_wgain else " + weight-space unit gain"), "experts": {}}

        def hess_job(e):
            pg = Tg = pd = Td = Hd = cdn = None; cd = np.zeros(0, np.int64)
            if do_gu:
                Hg = hessian(HS["gu"].cov(e), HS["gu"].mean[e], HS["gu"].rows[e], pooled["gu"], float(mm["gu"]), TAU["gu"])
                pg = MT.prep_hessian(Hg, su["gu"], cols_gu); Tg = ME.ldl_feedback(pg[1], a.block_gu)
            if do_dn:
                Hd = hessian(HS["dn"].cov(e), HS["dn"].mean[e], HS["dn"].rows[e], pooled["dn"], float(mm["dn"]), TAU["dn"])
                cd = MT.outlier_channels(Hd)
                cdn = ME.col_rms_scales(Wdn[e], cd)
                pd = MT.prep_hessian(Hd * np.outer(cdn, cdn), su["dn"], cd); Td = ME.ldl_feedback(pd[1], a.block_dn)
            return e, pg, Tg, cd, pd, Td, Hd, cdn

        BE = 8
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [None] * len(ex); nxt = 0
            for c0 in range(0, len(ex), BE):
                while nxt < min(len(ex), c0 + 2 * BE):
                    futs[nxt] = pool.submit(hess_job, ex[nxt]); nxt += 1
                te = time.time(); chunk = [futs[k].result() for k in range(c0, min(len(ex), c0 + BE))]
                PR = (("up",) if do_gu else ()) + (("down",) if do_dn else ())
                Wl = {p: (dense(p, [c[0] for c in chunk]) if p == "up" else [Wdn[c[0]] for c in chunk]) for p in PR}
                n = len(chunk); encs = {"up": [None] * n, "down": [None] * n}
                if do_gu:
                    gu = ME.encode_batch(Wl["up"], [su["gu"]] * n, [cols_gu] * n, [c[1] for c in chunk],
                                         [c[2] for c in chunk], block=a.block_gu, kbits=units["gu"])
                    for i_ in range(n):
                        encs["up"][i_] = gu[i_]
                        if not a.no_wgain:
                            for p, enc in (("up", gu[i_]),):
                                f = wgain_runtime(Wl[p][i_].astype(np.float64), enc, Wl[p][i_].shape[1], None)
                                enc["wgain"] = float(np.mean(f)); enc["wg_rows"] = f.astype(np.float32); enc["scale"] = (enc["scale"] * f).astype(np.float32)
                if do_dn:
                    dn = ME.encode_batch([Wl["down"][i_] / chunk[i_][7][None, :] for i_ in range(n)], [su["dn"]] * n, [c[3] for c in chunk],
                                         [c[4] for c in chunk], [c[5] for c in chunk], block=a.block_dn, kbits=units["dn"])
                    for i_ in range(n):
                        enc = dn[i_]; c = chunk[i_]; cs = c[7].copy()
                        W0 = Wl["down"][i_].astype(np.float64); A0 = ME.dequant(enc, W0.shape[1]) * cs[None, :]
                        s_ = ME.col_refit(W0, A0, c[6], c[3]); cs = cs * s_
                        f_ = ME.unit_gain_rows(W0, A0 * s_[None, :], c[6]); enc["scale"] = (enc["scale"] * f_).astype(np.float32)
                        if not a.no_wgain:
                            f = wgain_runtime(W0, enc, W0.shape[1], cs)
                            enc["wgain"] = float(np.mean(f)); enc["wg_rows"] = f.astype(np.float32); enc["scale"] = (enc["scale"] * f).astype(np.float32)
                        enc["cs"] = cs.astype(np.float32); encs["down"][i_] = enc
                for k_, c in enumerate(chunk):
                    e = c[0]; r = {}
                    for p in PR:
                        enc = encs[p][k_]
                        res[p]["packed"].append(enc["packed"]); res[p]["scale"].append(enc["scale"]); res[p]["k"].append(enc["kbits"])
                        res[p]["wg"].append(enc.get("wg_rows", np.ones(enc["scale"].shape[0], np.float32)))
                        res[p]["cs"].append(enc.get("cs", np.ones(Wl[p][k_].shape[1], np.float32)))
                        res[p]["ocol"].append(np.asarray(enc["out_cols"], np.int32)); res[p]["wout"].append(enc["out_w"])
                        r[p] = {"rel_err_H": enc["rel_err_H"], "gain": enc["gain"], "n_out": int(len(enc["out_cols"])), "kbits": enc["kbits"],
                                "wgain": enc.get("wgain", 1.0)}
                    r["dn_outlier_cols"] = c[3].tolist(); rep["experts"][str(e)] = r
                    futs[c0 + k_] = None
                print(f"L{L} experts {chunk[0][0]}-{chunk[-1][0]}: " + " ".join(
                    f"{p} relH {np.median([encs[p][k]['rel_err_H'] for k in range(n)]):.5f} wg {np.mean([encs[p][k].get('wgain', 1.0) for k in range(n)]):.3f}" for p in PR)
                      + f"  {(time.time()-te)/n:.2f}s/expert  elapsed {(time.time()-t0)/60:.1f} min", flush=True)
        tens = {}
        for p in [p for p in res if res[p]["packed"]]:
            m = f"backbone.layers.{L}.mixer.switch_mlp.{'fc1' if p == 'up' else 'fc2'}"
            words = [x.size for x in res[p]["packed"]]
            tens[m + ".jt_packed"] = mx.array(np.concatenate([x.ravel() for x in res[p]["packed"]]))
            tens[m + ".jt_off"] = mx.array(np.concatenate([[0], np.cumsum(words)]).astype(np.int64))
            tens[m + ".jt_kbits"] = mx.array(np.array(res[p]["k"], np.float32))
            if p == "down":
                tens[m + ".jt_cs"] = mx.array(np.stack(res[p]["cs"]).astype(np.float32))
            tens[m + ".jt_scale"] = mx.array(np.stack(res[p]["scale"]))
            tens[m + ".jt_su"] = mx.array(su["dn" if p == "down" else "gu"])
            nmax = max(1, max(len(c) for c in res[p]["ocol"]))
            oc = np.full((len(res[p]["ocol"]), nmax), -1, np.int32); wo = np.zeros((len(res[p]["ocol"]), res[p]["scale"][0].shape[0], nmax), np.float16)
            for i, (c, w) in enumerate(zip(res[p]["ocol"], res[p]["wout"])):
                oc[i, :len(c)] = c; wo[i, :, :len(c)] = w
            tens[m + ".jt_ocol"] = mx.array(oc); tens[m + ".jt_wout"] = mx.array(wo)
        mx.eval(list(tens.values()))
        # side file (never shipped): per-row weight-space gain factors already folded into jt_scale, so a variant
        # with the encoder's own (H-weighted) gain is jt_scale / wgain without re-encoding (gain-rule A/B)
        side = {f"backbone.layers.{L}.mixer.switch_mlp.{'fc1' if p == 'up' else 'fc2'}.wgain": mx.array(np.stack(res[p]["wg"])) for p in res if res[p]["wg"]}
        mx.save_safetensors(str(out / f"L{L:02d}.wgain.safetensors"), side)
        tmp = out / f".L{L:02d}.tmp.safetensors"; mx.save_safetensors(str(tmp), tens); tmp.replace(dst)
        errs = {p: float(np.median([v[p]["rel_err_H"] for v in rep["experts"].values()])) for p in ("up", "down") if res[p]["packed"]}
        wgs = {p: float(np.mean([v[p]["wgain"] for v in rep["experts"].values()])) for p in ("up", "down") if res[p]["packed"]}
        rep["median_rel_err_H"] = errs; rep["mean_wgain"] = wgs; rep["minutes"] = (time.time() - t0) / 60
        (out / f"L{L:02d}.json").write_text(json.dumps(rep, indent=1))
        print(f"L{L} DONE {rep['minutes']:.1f} min  median rel-H {errs}  mean wgain {wgs}", flush=True)
        del res, tens, Wdn; SI.release(); mx.clear_cache()


if __name__ == "__main__":
    main()
