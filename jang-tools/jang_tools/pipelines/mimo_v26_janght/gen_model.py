"""Exact-source MiMo-V2.6 model for native-trace generation on a 128 GB Mac (INTERNAL, 2026-10-14).

The routed experts are 150 GiB of MXFP4, so they cannot all be resident. This builds the stock v26 runtime model
(jang_tools.mimo_v2.v26_model.Model, the same module code SourceStream uses) with every non-expert tensor resident and
the experts of the first `resident` MoE layers resident; the other layers' expert stacks are read from the stage
(mimot.stage) just before their MoE runs, evaluated, and released. A background thread reads the next streamed layer's
file through the page cache while the current one computes.

Numerics are the source's: same modules, same raw MXFP4 bytes, same bf16 non-experts. The only difference from a
fully-resident model is WHEN tensors are read. Works with mlx_lm caches and BatchGenerator (any batch shape).
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from jang_tools.mimo_v2.v26_model import Model, MoE
from mimot.stage import Stage, PROJ


class _Prefetch:
    """Reads a file through the page cache in a background thread (bytes discarded)."""

    def __init__(self):
        self.t = None

    def start(self, path: Path):
        self.wait()

        def run():
            buf = bytearray(64 << 20)
            with open(path, "rb", buffering=0) as f:
                while f.readinto(buf):
                    pass
        self.t = threading.Thread(target=run, daemon=True); self.t.start()

    def wait(self):
        if self.t is not None:
            self.t.join(); self.t = None


class StreamedMoE(MoE):
    store = None  # set by build_model

    def __call__(self, x):
        st = StreamedMoE.store
        i = self._mimot_layer
        if i in st.resident:
            return super().__call__(x)
        st.pf.wait()
        d = mx.load(str(st.path(i)))
        for p in PROJ:
            lin = getattr(self.switch_mlp, p)
            lin.weight = d[f"model.layers.{i}.mlp.switch_mlp.{p}.weight"]
            lin.scales = d[f"model.layers.{i}.mlp.switch_mlp.{p}.scales"]
        nxt = st.next_streamed(i)
        if nxt is not None:
            st.pf.start(st.path(nxt))
        out = super().__call__(x)
        mx.eval(out)
        for p in PROJ:
            lin = getattr(self.switch_mlp, p)
            lin.weight = st.ph_w; lin.scales = st.ph_s
        del d
        st.loads += 1
        return out


class _Store:
    def __init__(self, stage: Stage, moe_layers: list[int], resident: set[int]):
        self.stage, self.moe_layers, self.resident = stage, moe_layers, resident
        self.streamed = [i for i in moe_layers if i not in resident]
        self.pf = _Prefetch()
        self.ph_w = mx.zeros((1, 1, 1), mx.uint32); self.ph_s = mx.zeros((1, 1, 1), mx.uint8)
        self.loads = 0

    def path(self, i: int) -> Path:
        return self.stage.stage / "experts" / f"L{i:02d}.safetensors"

    def next_streamed(self, i: int):
        j = self.streamed.index(i)
        return self.streamed[(j + 1) % len(self.streamed)] if self.streamed else None


def build_model(stage_dir: str, src: str, resident: int) -> tuple[Model, _Store]:
    """resident = number of MoE layers (lowest indices first) whose experts stay in memory."""
    st = Stage(stage_dir, src)
    a = st.args
    model = Model(a)
    moe_layers = [i for i in range(a.num_hidden_layers) if a.moe_layer_freq[i]]
    res = set(moe_layers[:resident])
    store = _Store(st, moe_layers, res)
    StreamedMoE.store = store
    for i in moe_layers:
        mlp = model.model.layers[i].mlp
        for p in PROJ:
            lin = getattr(mlp.switch_mlp, p)
            q = lin.to_quantized(group_size=32, bits=4, mode="mxfp4")
            if getattr(q, "biases", None) is not None:
                q.biases = None
            q.weight = store.ph_w; q.scales = store.ph_s            # never evaluate the random init
            setattr(mlp.switch_mlp, p, q)
        mlp.__class__ = StreamedMoE
        object.__setattr__(mlp, "_mimot_layer", i)
    w = dict(st.ne)
    for i in sorted(res):
        d = st.experts(i)
        for p in PROJ:
            for s in ("weight", "scales"):
                w[f"model.layers.{i}.mlp.switch_mlp.{p}.{s}"] = d[f"model.layers.{i}.mlp.switch_mlp.{p}.{s}"]
    model.load_weights(list(w.items()), strict=False)
    # every parameter must now be a real tensor except the streamed layers' placeholders
    from mlx.utils import tree_flatten
    for k, v in tree_flatten(model.parameters()):
        if k.endswith((".weight", ".scales")) and "switch_mlp" in k:
            li = int(k.split(".")[2])
            assert (v.size == 1) == (li not in res), f"expert tensor state wrong for {k}: size {v.size}"
        else:
            assert k in w, f"parameter {k} not loaded from the stage"
    mx.eval(model.parameters())
    return model, store
