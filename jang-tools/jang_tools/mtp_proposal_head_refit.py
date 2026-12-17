"""Calibrated MTP draft head: one-tensor q8/g64 -> q4/g64 imatrix refit.

The runtime's default proposal head is an RTN q4 requant of the bundle's
calibrated q8/g64 lm_head, built in memory at load. RTN rounding costs
acceptance (73% -> 65.5% measured), which is what keeps depth 3+ below
breakeven. This tool produces the calibrated alternative: the SAME q8/g64
head, dequantized and refit to q4/g64 with the ORIGINAL conversion imatrix
(per-input-channel E[x^2]) through the proven weighted-ALS path
(qwen4_exp.affine_mx.refit_quantize_mx — the exact code that quantized the
bundles in the first place).

Ships as a small sidecar `vmlx_mtp_proposal_head.safetensors` (packed q4
codes + f16 scales/biases, ~380 MB) and registers it in the stamp as an
ADDITIVE `draft_artifact` block — stamp `version` stays 1, `source`
semantics unchanged. Runtime contract for the artifact:

  - A runtime that does not know the field ignores it (RTN fallback, as
    today). Fail-open is preserved.
  - A runtime that uses it MUST sha256-verify the file against the stamp
    and fall back to the RTN rebuild on any mismatch/read error.
  - `acceptance_validated` starts false; it flips true only after a
    measured A/B on the live runtime (never assume — the RTN numbers were
    measured, the calibrated numbers must be too).
  - Risk-free by construction either way: target verification always uses
    the checkpoint head; the draft copy can only shape proposals.

Head-guard rules apply in full (jang_tools.mtp_head_guard): the bundle
head is MEASURED before use, config-vs-shard mismatch refuses, and when
several bundles are passed the tool verifies their lm_head trios are
byte-identical before reusing one refit across them.

Usage:
  python -m jang_tools.mtp_proposal_head_refit --imatrix <diag.safetensors> \
      <bundle> [<bundle> ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import tempfile
import time
from pathlib import Path

import mlx.core as mx

from jang_tools.mtp_head_guard import STAMP_NAME, measure_lm_head, shard_header

# In a SUBDIRECTORY on purpose: the vmlx qwen4_exp loader (and possibly
# others) merges every *.safetensors in the bundle ROOT and hard-fails on
# duplicate keys ("duplicate qwen4_exp tensor lm_head.biases", vmlx .52).
# Non-index tensor files must never live in the bundle root.
ARTIFACT_NAME = "mtp_draft/vmlx_mtp_proposal_head.safetensors"
DRAFT_BITS, DRAFT_GS = 4, 64


def load_lm_head(bundle: Path):
    """The bundle's own lm_head trio (packed weight, scales, biases)."""
    wm = json.loads((bundle / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for suf in (".weight", ".scales", ".biases"):
        name = "lm_head" + suf
        out[suf] = mx.load(str(bundle / wm[name]))[name]
    return out  # keys: .weight/.scales/.biases


def lm_head_trio_sha(bundle: Path) -> str:
    wm = json.loads((bundle / "model.safetensors.index.json").read_text())["weight_map"]
    h = hashlib.sha256()
    for suf in (".weight", ".scales", ".biases"):
        name = "lm_head" + suf
        shard = bundle / wm[name]
        hdr = shard_header(shard)
        off = 8 + struct.unpack("<Q", open(shard, "rb").read(8))[0]
        a, b = hdr[name]["data_offsets"]
        with open(shard, "rb") as f:
            f.seek(off + a)
            rem = b - a
            while rem:
                chunk = f.read(min(1 << 24, rem))
                h.update(chunk)
                rem -= len(chunk)
    return h.hexdigest()


def weighted_nmse(w_ref: mx.array, w_hat: mx.array, diag: mx.array) -> float:
    d = diag.astype(mx.float32)[None, :]
    num = ((w_ref - w_hat) ** 2 * d).sum()
    den = (w_ref ** 2 * d).sum()
    return float(num / den)


def refit(bundle: Path, diag: mx.array):
    """Returns (artifact_tensors, report) for one bundle's head."""
    trio = load_lm_head(bundle)
    bits, gs, mode, tied = measure_lm_head(bundle)  # guard: hard-stops on lies
    assert (bits, gs, mode, tied) == (8, 64, "affine", False), \
        f"refit is only settled for untied q8/g64 affine heads, got q{bits}/g{gs} {mode}"

    w = mx.dequantize(trio[".weight"], trio[".scales"], trio[".biases"],
                      group_size=gs, bits=bits).astype(mx.float32)

    # RTN baseline — exactly what the runtime builds today
    rw, rs, rb = mx.quantize(w, group_size=DRAFT_GS, bits=DRAFT_BITS)
    w_rtn = mx.dequantize(rw, rs, rb, group_size=DRAFT_GS, bits=DRAFT_BITS)

    # calibrated — the proven weighted-ALS refit used by the conversion itself
    from jang_tools.qwen4_exp.affine_mx import refit_quantize_mx
    t0 = time.time()
    cw, cs, cb = refit_quantize_mx(w, diag, DRAFT_GS, DRAFT_BITS)
    mx.eval(cw, cs, cb)
    fit_s = time.time() - t0
    w_cal = mx.dequantize(cw, cs.astype(mx.float32), cb.astype(mx.float32),
                          group_size=DRAFT_GS, bits=DRAFT_BITS)

    report = {
        "weighted_nmse_rtn_q4": weighted_nmse(w, w_rtn, diag),
        "weighted_nmse_calibrated_q4": weighted_nmse(w, w_cal, diag),
        "plain_nmse_rtn_q4": weighted_nmse(w, w_rtn, mx.ones(w.shape[1])),
        "plain_nmse_calibrated_q4": weighted_nmse(w, w_cal, mx.ones(w.shape[1])),
        "fit_seconds": round(fit_s, 1),
    }
    tensors = {"lm_head.weight": cw,
               "lm_head.scales": cs.astype(mx.float16),
               "lm_head.biases": cb.astype(mx.float16)}
    return tensors, report


def write_artifact(bundle: Path, tensors: dict) -> str:
    """Atomic sidecar write (never in-place); returns sha256."""
    (bundle / ARTIFACT_NAME).parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=(bundle / ARTIFACT_NAME).parent,
                               prefix=".draft_head_", suffix=".safetensors")
    os.close(fd)
    try:
        mx.save_safetensors(tmp, tensors)
        os.replace(tmp, bundle / ARTIFACT_NAME)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    h = hashlib.sha256()
    with open(bundle / ARTIFACT_NAME, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def register_in_stamp(bundle: Path, sha: str, report: dict, imatrix_desc: str):
    """Additive read-modify-write of the stamp; version stays 1."""
    p = bundle / STAMP_NAME
    stamp = json.loads(p.read_text())
    assert stamp.get("eligible") is True, \
        "draft artifact only makes sense on an eligible bundle"
    stamp["draft_artifact"] = {
        "file": ARTIFACT_NAME,
        "sha256": sha,
        "bits": DRAFT_BITS, "group_size": DRAFT_GS, "mode": "affine",
        "method": ("imatrix-weighted affine ALS refit of the bundle's own "
                   "q8/g64 lm_head (qwen4_exp.affine_mx.refit_quantize_mx)"),
        "imatrix": imatrix_desc,
        "weighted_nmse": {"rtn_q4": report["weighted_nmse_rtn_q4"],
                          "calibrated_q4": report["weighted_nmse_calibrated_q4"]},
        "acceptance_validated": False,
        "notes": ("Runtimes unaware of this block keep the RTN rebuild "
                  "(fail-open). Users of the artifact must sha256-verify and "
                  "fall back to RTN on mismatch. acceptance_validated flips "
                  "true only after a measured live A/B."),
    }
    fd, tmp = tempfile.mkstemp(dir=bundle, prefix=".mtp_head_", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(stamp, f, indent=1)
        f.write("\n")
    os.replace(tmp, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imatrix", required=True,
                    help="capture diag.safetensors containing lm_head.diag")
    ap.add_argument("--imatrix-desc", default=None,
                    help="provenance string recorded in the stamp")
    ap.add_argument("bundles", nargs="+")
    a = ap.parse_args()

    cap = mx.load(a.imatrix)
    if "lm_head.diag" not in cap:
        raise SystemExit(f"{a.imatrix} has no lm_head.diag — a capture that "
                         "never saw the head cannot calibrate it (do NOT fall "
                         "back to unweighted: that would be RTN with extra steps)")
    diag = cap["lm_head.diag"]
    desc = a.imatrix_desc or f"{Path(a.imatrix).name} lm_head.diag"

    bundles = [Path(b).expanduser() for b in a.bundles]
    shas = {b: lm_head_trio_sha(b) for b in bundles}
    first = bundles[0]
    for b in bundles[1:]:
        if shas[b] != shas[first]:
            raise SystemExit(f"{b.name} lm_head differs from {first.name} — "
                             "refit each distinct head separately")
    print(f"lm_head trio identical across {len(bundles)} bundle(s): "
          f"{shas[first][:16]}")

    tensors, report = refit(first, diag)
    print(json.dumps(report, indent=1))
    if report["weighted_nmse_calibrated_q4"] >= report["weighted_nmse_rtn_q4"]:
        raise SystemExit("REFUSING to ship: calibrated refit is not better "
                         "than RTN on the weighted objective")

    for b in bundles:
        sha = write_artifact(b, tensors)
        register_in_stamp(b, sha, report, desc)
        print(f"artifact + stamp: {b.name} sha256={sha[:16]}")


if __name__ == "__main__":
    main()
