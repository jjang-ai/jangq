"""Vision rows into the Inkling-2-Mini expert statistics (INTERNAL, 2026-11-23). MLX_ENABLE_TF32=0.

Same Capture as capture_mini (router-w^2-weighted, per (layer, pass) centered accumulators, native32 source model) on
the CALIB vision rows of vis_set_mini (image + question + Mini's own answer): the image tokens' activations reach the
routed experts exactly as at inference (vision tower BF16 as shipped -> features scattered over the image tokens after
embed_norm). Every row's w^2 is multiplied by --row-weight (default 3: the vision rows are ~3 % of the text tokens; x3
makes image-token directions count without swamping text). Output: CAP dir with L##_p#.safetensors + CALIB.json, merged
with the text captures by capture_to_v3 (several captures of the same layer are pooled like passes).
No held-out reservoir here (vision held-out rows are scored end to end by eval_ht_mini instead).

  python capture_vis_mini.py --model SRC --rows vision_rows.jsonl --layers 0-11 --out calib/capVA
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pylib")); sys.path.insert(0, str(HERE))
import mlx.core as mx  # noqa: E402

import capture_mini as CM  # noqa: E402
from vis_set_mini import preprocess  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--rows", required=True)
    ap.add_argument("--layers", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--row-weight", type=float, default=3.0); ap.add_argument("--chunk", type=int, default=2040)
    ap.add_argument("--max-rows", type=int, default=0)
    a = ap.parse_args()
    from jang_tools.inkling2.load import load_inkling2
    t0 = time.time()
    model, _ = load_inkling2(a.model, load_vision=True, native_experts=True, dtype=None, verbose=False)
    model.set_dtype(mx.float32)
    vt = model.vision_tower; vt.set_dtype(mx.bfloat16)          # the vision tower as shipped (BF16)
    mx.eval(model.parameters()); mx.set_cache_limit(16 << 30)
    cap = CM.Capture(model, CM.parse_layers(a.layers, model.args.num_hidden_layers), 0)
    cap.mode = "calib"; cap.row_weight = a.row_weight
    n_rows = n_tok = n_img = 0
    for line in open(a.rows):
        r = json.loads(line)
        if r["set"] != "calib":
            continue
        if a.max_rows and n_rows >= a.max_rows:
            break
        ids = r["ids"]
        pv, grid = preprocess(r["images"][0])
        x = mx.array([ids])
        emb = model.get_input_embeddings(x, pv.astype(mx.bfloat16), [grid]).astype(mx.float32)
        cap.new_forward(); cache = model.make_cache()
        for s in range(0, len(ids), a.chunk):
            cap.new_forward()
            h = model.model(None, cache, inputs_embeds=emb[:, s:s + a.chunk]); mx.eval(h)
        n_rows += 1; n_tok += len(ids); n_img += grid[1] * grid[2]
        if n_rows % 25 == 0:
            print(f"vision rows {n_rows} tok {n_tok} (image {n_img}) {n_tok/(time.time()-t0):.0f} tok/s", flush=True)
    meta = {"model": a.model, "corpus": [a.rows], "layers": sorted(cap.layers), "chunk": a.chunk, "reservoir": 0,
            "expert_dtype": "native32", "weighting": f"router w^2 x {a.row_weight}", "vision_tower": "bf16",
            "rows": {"calib": n_rows}, "tokens": {"calib": n_tok, "image": n_img}, "seconds": time.time() - t0}
    cap.save_calib(Path(a.out), meta)
    (Path(a.out) / "CAPTURE.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
