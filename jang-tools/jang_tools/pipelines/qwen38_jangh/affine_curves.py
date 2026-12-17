"""Affine 2/3-bit expert curves with the JANG_1L recipe, on the SAME experts and held-out rows as curves.py (INTERNAL).
The 1L's routed experts are affine 2-bit g64 (a few 3-bit) with the imatrix-weighted ALS refit (no GPTQ). This adds,
per layer: affine RTN 2-bit g64, imatrix-refit 2-bit g64, imatrix-refit 3-bit g64 joint NMSE into curves.json
(keys affine_joint2, affine_imx_joint2, affine_imx_joint3), so JANGH and the 1L format are compared at equal footing.
MLX_ENABLE_TF32=0."""
import json, os, sys
from pathlib import Path
import mlx.core as mx, numpy as np
HOME = Path.home()
sys.path.insert(0, str(HOME / "q38fn-jangh")); sys.path.insert(0, str(HOME / "jang" / "jang-tools")); sys.path.insert(0, str(HOME / "q38fn-jangh" / "jang-tools-snapshot"))
from q38.stream_fwd import read_headers, Source
from jang_tools.qwen4_exp.affine_mx import refit_quantize_mx

assert os.environ.get("MLX_ENABLE_TF32") == "0"
src, stats_p, diag_p, curves_p = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
S = Source(src, read_headers(src)); st = mx.load(stats_p); dg = mx.load(diag_p); curves = json.loads(curves_p.read_text())
I = 640
for L in range(48):
    rec = curves.get(str(L))
    if rec is None or "affine_imx_joint2" in rec:
        continue
    ex = rec["experts"]; exa = mx.array(np.array(ex, np.int32))
    gu = S.get(f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"); dn = S.get(f"model.language_model.layers.{L}.mlp.experts.down_proj")
    W = {"gate": gu[exa, :I, :].astype(mx.float32), "up": gu[exa, I:, :].astype(mx.float32), "down": dn[exa].astype(mx.float32)}
    b = f"language_model.layers.{L}.mlp"
    Xte = st[b + ".te_rows"].astype(mx.float32); ti = np.asarray(st[b + ".te_rows_topk_idx"]); tw = np.asarray(st[b + ".te_rows_topk_w"])
    te = []
    for i, e in enumerate(ex):
        r, s = np.nonzero(ti == e)
        X = Xte[mx.array(r.astype(np.int32))]; w2 = mx.array((tw[r, s] ** 2).astype(np.float32))[:, None]
        g, u = X @ W["gate"][i].T, X @ W["up"][i].T; y = (g * mx.sigmoid(g) * u) @ W["down"][i].T
        mx.eval(X, y); te.append((X, w2, y))
    den = sum(float((w2 * y ** 2).sum()) for X, w2, y in te)
    gdiag = dg[f"{b}.switch_mlp.gate_proj.expert_diag"][exa]; ddiag = dg[f"{b}.switch_mlp.down_proj.expert_diag"][exa]

    def deq(M, bits, imp):
        if imp is None:
            q, s_, bi = mx.quantize(M.astype(mx.bfloat16), group_size=64, bits=bits)
        else:
            q, s_, bi = refit_quantize_mx(M, imp, 64, bits)
        return mx.dequantize(q, s_.astype(mx.float32), bi.astype(mx.float32), group_size=64, bits=bits)

    def joint(bits, imx):
        Wq = {n: mx.stack([deq(W[n][i], bits, (gdiag[i] if n != "down" else ddiag[i]) if imx else None) for i in range(len(ex))]) for n in W}
        num = 0.0
        for i, (X, w2, y) in enumerate(te):
            g, u = X @ Wq["gate"][i].T, X @ Wq["up"][i].T
            num += float((w2 * ((g * mx.sigmoid(g) * u) @ Wq["down"][i].T - y) ** 2).sum())
        return num / den
    rec["affine_joint2"] = joint(2, False); rec["affine_imx_joint2"] = joint(2, True); rec["affine_imx_joint3"] = joint(3, True)
    curves[str(L)] = rec
    tmp = curves_p.with_suffix(".tmp"); tmp.write_text(json.dumps(curves, indent=1)); tmp.replace(curves_p)
    print(f"L{L:2d} JANGH2 {rec['jangh_joint2']:.4f} JANGH3 {rec['jangh_joint3']:.4f} | affine RTN2 {rec['affine_joint2']:.4f} "
          f"1L-recipe imatrix2 {rec['affine_imx_joint2']:.4f} imatrix3 {rec['affine_imx_joint3']:.4f}", flush=True)
    del gu, dn, W, te; S.cache.clear(); mx.clear_cache()
print("AFFINE CURVES DONE")
