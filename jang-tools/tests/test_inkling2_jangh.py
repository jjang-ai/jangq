"""Inkling2 JANGH (jangtq2) evaluation path: decoder parity with vMLX + a tiny JANGH bundle through load_inkling2."""
from __future__ import annotations
import os

import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from jang_tools.inkling2 import Model, ModelArgs
from jang_tools.inkling2 import jangh as JH

FIXTURE = Path(__file__).parent / "fixtures" / "inkling2" / "reference_loop.npz"
VMLX = Path(os.environ.get("VMLX_ROOT", ""))


def pack_bitstream(q: np.ndarray, bits: int) -> np.ndarray:
    """LSB-first bitstream of `bits`-wide codes into uint32 words (independent reference packer)."""
    *lead, K = q.shape
    flat = q.reshape(-1, K).astype(np.uint64)
    out = np.zeros((flat.shape[0], K * bits // 32), np.uint32)
    for r in range(flat.shape[0]):
        acc, nb, w = 0, 0, 0
        for v in flat[r]:
            acc |= int(v) << nb; nb += bits
            while nb >= 32:
                out[r, w] = acc & 0xFFFFFFFF; acc >>= 32; nb -= 32; w += 1
    return out.reshape(*lead, K * bits // 32)


def encode_rtn(W: np.ndarray, bits: int):
    """Plain codebook RTN in the rotated basis (enough to exercise the format; not the GPTQ encoder)."""
    Wr = np.array(JH.h32(mx.array(W.astype(np.float32))), np.float64)
    cb = JH.codebook(bits).astype(np.float64)
    s = np.sqrt((Wr ** 2).mean(-1)) + 1e-12
    q = np.abs((Wr / s[..., None])[..., None] - cb).argmin(-1).astype(np.uint8)
    return pack_bitstream(q, bits), s.astype(np.float16), q


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_codebook_and_unpack_roundtrip(bits):
    rng = np.random.default_rng(bits)
    q = rng.integers(0, 1 << bits, size=(3, 5, 64)).astype(np.uint8)
    p = pack_bitstream(q, bits)
    got = np.array(JH.unpack_bitstream(mx.array(p), bits, 64))
    assert np.array_equal(got, q)
    cb = JH.codebook(bits)
    assert np.all(np.diff(cb) > 0) and np.allclose(cb, -cb[::-1])


@pytest.mark.skipif(not (VMLX / "vmlx_engine" / "jangh" / "format.py").exists(), reason="vMLX not on this machine")
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_decode_matches_vmlx(bits):
    sys.path.insert(0, str(VMLX))
    from vmlx_engine.jangh import format as rt
    from vmlx_engine.jangh import contract as ct
    rng = np.random.default_rng(10 + bits)
    W = rng.normal(size=(4, 8, 128)).astype(np.float32)
    p, s, _ = encode_rtn(W, bits)
    ours = JH.decode(mx.array(p), mx.array(s), bits, 128)
    theirs = rt.h32(rt.dequant_rows(rt.unpack_bitstream(mx.array(p), bits, 128), mx.array(s), bits))
    assert bool(mx.array_equal(ours, theirs).item())
    assert ct.validate_format({"jangtq": JH.jangtq_declaration(), "quantization": {"x": {"mode": "jangtq2", "bits": bits}}})


@pytest.fixture(scope="module")
def ref():
    if not FIXTURE.exists():
        pytest.skip("reference_loop.npz fixture missing")
    return np.load(FIXTURE)


def build_dense(ref):
    meta = json.loads(bytes(ref["config_json"]).decode())
    m = Model(ModelArgs.from_dict(meta)); m.expert_dtype = mx.float32
    sw = m.sanitize({k[2:]: mx.array(ref[k]) for k in ref.files if k.startswith("w/")})
    drafter = {k: sw.pop(k) for k in [k for k in sw if k.startswith("mtp_drafter.")]}
    for k, v in drafter.items():
        m.mtp_drafter[k[len("mtp_drafter."):]] = v
    m.update(tree_unflatten(list(sw.items()))); m.eval(); mx.eval(m.parameters())
    return m, meta, sw, drafter


def test_jangh_bundle_loads_and_runs(ref, tmp_path):
    from jang_tools.inkling2.load import load_inkling2
    dense, meta, sw, drafter = build_dense(ref)
    a = dense.args
    bits_of = {"gate_proj": 2, "up_proj": 2, "down_proj": 3}
    tensors, quant, expect = {}, {}, {}
    for k, v in sw.items():
        if ".switch_mlp." in k and k.endswith(".weight"):
            mod = k[: -len(".weight")]; proj = mod.rsplit(".", 1)[1]; b = bits_of[proj]
            p, s, _ = encode_rtn(np.array(v, np.float32), b)
            tensors[mod + ".tq2_packed"] = mx.array(p); tensors[mod + ".tq2_scales"] = mx.array(s)
            quant[mod] = {"mode": "jangtq2", "bits": b, "rotation": "hadamard32"}
            expect[mod + ".weight"] = JH.decode(mx.array(p), mx.array(s), b, v.shape[-1])
        else:
            tensors[k] = v
    for k, v in drafter.items():
        tensors["mtp_drafter." + k] = v
    cfg = dict(meta); cfg["quantization"] = quant; cfg["jangtq"] = JH.jangtq_declaration()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    m, _ = load_inkling2(tmp_path, verbose=False, dtype=None, expert_dtype=mx.float32, load_vision=False)
    got = dict(tree_flatten(m.parameters()))
    for k, v in expect.items():
        assert bool(mx.array_equal(got[k], v).item()), k
    # the decoded weights are what the forward uses: replace the dense model's experts with them -> identical logits
    dense.update(tree_unflatten(list(expect.items())))
    ids = mx.array(np.random.default_rng(0).integers(0, a.vocab_size, size=(1, 29)))
    l1, l2 = m(ids), dense(ids)
    assert float(mx.max(mx.abs(l1 - l2)).item()) < 1e-4
    # and the quantization actually changed something (the test would be vacuous otherwise)
    dense2, *_ = build_dense(ref)
    assert float(mx.max(mx.abs(dense2(ids) - l1)).item()) > 1e-3
