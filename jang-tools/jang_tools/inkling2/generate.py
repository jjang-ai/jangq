"""Batched generation for Inkling2 / Inkling2 Mini (exact ragged batching).

Design (keeps ragged batches exact):
  * every prompt is prefilled ALONE (chunked) into its own ``Inkling2Cache`` (temporal-order
    KV per layer and per loop pass, 4 conv states per layer, absolute positions);
  * decode runs all active rows as one [B, 1] batch: every per-token op (projections, short
    convs over the stacked per-row conv states, block attention residuals, message gates,
    router, experts, lm_head) is batched, and only the position-dependent attention part
    (log scaling, KV append, relative bias, sinks) runs per row on that row's own cache
    (``Inkling2Attention._positional``), so there is no padding and no shared position;
  * continuous batching: a finished row (EOS or max_new_tokens) is written out and its slot
    refilled with the next prompt.

The only batch-dependence left is the summation order of the batched matmuls (B rows vs 1),
i.e. fp noise; it can flip a token only at a logit / routing near-tie.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

import mlx.core as mx
import numpy as np

from .model import Inkling2LayerCache

EOS = 200006
MESSAGE_MODEL = 200001          # <|message_model|>
CONTENT_THINKING = 200008       # <|content_thinking|>
CONTENT_TEXT = 200004           # <|content_text|>  (anything else after <|message_model|> = a tool name)


def stable_seed(row_id: str) -> int:
    """Per-row sampling seed: first 8 bytes of sha256(id), as an unsigned 63-bit int."""
    return int.from_bytes(hashlib.sha256(row_id.encode()).digest()[:8], "little") >> 1


class RowGroupLayerCache:
    """One cache slot seen across a batch of rows: conv states are stacked per call;
    the attention path detects ``rows`` and runs its positional part per row."""

    def __init__(self, rows: list):
        self.rows = rows

    def conv_state(self, slot: int):
        st = [r.conv_state(slot) for r in self.rows]
        if any(s is None for s in st):
            return None if all(s is None for s in st) else _missing(st)
        return mx.concatenate(st, axis=0)

    def set_conv_state(self, slot: int, state: mx.array) -> None:
        for i, r in enumerate(self.rows):
            r.set_conv_state(slot, state[i:i + 1])


def _missing(st):
    raise ValueError("ragged batch: some rows have no conv state (prefill every row first)")


class BatchCache:
    def __init__(self, row_caches: list):
        self.row_caches = row_caches

    def __getitem__(self, slot: int) -> RowGroupLayerCache:
        return RowGroupLayerCache([c[slot] for c in self.row_caches])

    def __len__(self) -> int:
        return len(self.row_caches[0])


class PaddedBatchLayerCache(Inkling2LayerCache):
    """Lockstep ragged batch for one cache slot: one [B, H, cap, D] buffer in shared *slot time*.

    Row r is left-padded by ``pad[r]`` slots (masked); its absolute position = slot time -
    ``row_offset[r]``. All rows append one token per decode step, so the distance from the query
    to buffer slot j is the same for every row (one shared relative-bias gather) and sliding
    compaction drops the same slots for every row. Built from per-row prefilled caches by
    ``from_rows`` (sliding rows keep only their last window-1 entries, the rest can never be
    seen again) and split back by ``to_rows``.
    """
    padded = True

    @classmethod
    def from_rows(cls, rows: list, step: int = 256) -> "PaddedBatchLayerCache":
        window = rows[0].window
        segs = []
        for c in rows:
            n = c.count if window is None else min(c.count, max(window - 1, 0))
            lo = c.count - n
            segs.append((c.keys[:, :, lo:c.count], c.values[:, :, lo:c.count], c.seen, n))
        L = max(n for *_, n in segs)
        self = cls(window=window, step=step)
        k0, v0 = segs[0][0], segs[0][1]
        H, D, Dv = k0.shape[1], k0.shape[3], v0.shape[3]
        cap = ((max(L, 1) + step - 1) // step) * step
        ks, vs, pad, off = [], [], [], []
        for k, v, seen, n in segs:
            p = L - n
            ks.append(mx.concatenate([mx.zeros((1, H, p, D), k.dtype), k,
                                      mx.zeros((1, H, cap - L, D), k.dtype)], axis=2))
            vs.append(mx.concatenate([mx.zeros((1, H, p, Dv), v.dtype), v,
                                      mx.zeros((1, H, cap - L, Dv), v.dtype)], axis=2))
            pad.append(p)
            off.append(L - seen)
        self.keys, self.values = mx.concatenate(ks, 0), mx.concatenate(vs, 0)
        self.count, self.start, self.seen = L, 0, L
        self.pad = mx.array(pad, dtype=mx.int32)
        self.row_offset = mx.array(off, dtype=mx.int32)
        self.conv = [mx.concatenate([c.conv[s] for c in rows], 0) for s in range(4)]
        return self

    def to_rows(self, step: int = 256) -> list:
        out = []
        pad, off = np.array(self.pad).tolist(), np.array(self.row_offset).tolist()
        for r in range(self.keys.shape[0]):
            lo = max(pad[r] - self.start, 0)                 # first real buffer slot of this row
            c = Inkling2LayerCache(window=self.window, step=step)
            k = self.keys[r:r + 1, :, lo:self.count]
            v = self.values[r:r + 1, :, lo:self.count]
            n = k.shape[2]
            cap = ((max(n, 1) + step - 1) // step) * step
            c.keys = mx.concatenate([k, mx.zeros(k.shape[:2] + (cap - n, k.shape[3]), k.dtype)], axis=2)
            c.values = mx.concatenate([v, mx.zeros(v.shape[:2] + (cap - n, v.shape[3]), v.dtype)], axis=2)
            c.count, c.seen = n, self.seen - off[r]
            c.start = c.seen - n
            c.conv = [st[r:r + 1] for st in self.conv]
            out.append(c)
        return out


class PaddedBatchCache:
    def __init__(self, layers: list):
        self.layers = layers

    def __getitem__(self, slot: int):
        return self.layers[slot]

    def __len__(self):
        return len(self.layers)

    @classmethod
    def from_row_caches(cls, row_caches: list, step: int = 256) -> "PaddedBatchCache":
        return cls([PaddedBatchLayerCache.from_rows([rc[i] for rc in row_caches], step)
                    for i in range(len(row_caches[0]))])

    def to_row_caches(self, step: int = 256) -> list:
        per_slot = [lc.to_rows(step) for lc in self.layers]
        return [_RowCache([per_slot[i][r] for i in range(len(per_slot))]) for r in range(len(per_slot[0]))]


class _RowCache:
    def __init__(self, layers):
        self.layers = layers

    def __getitem__(self, i):
        return self.layers[i]

    def __len__(self):
        return len(self.layers)


def prefill(model, ids: list[int], chunk: int = 2048, step: int = 256):
    """Prefill one prompt alone. Returns (cache, fp32 logits of the last prompt position)."""
    cache = model.make_cache(step=step)
    logits = None
    for lo in range(0, len(ids), chunk):
        logits = model(mx.array([ids[lo:lo + chunk]]), cache)[:, -1]
        mx.eval(logits)
    return cache, logits[0]


def decode_step(model, caches, tokens: list[int]) -> mx.array:
    """One batched decode step -> fp32 logits [B, V]. `caches` is a list of per-row caches
    (per-row positional loop) or a PaddedBatchCache (lockstep, fully batched)."""
    bc = caches if isinstance(caches, PaddedBatchCache) else BatchCache(caches)
    h = model.model(mx.array(tokens, dtype=mx.int32)[:, None], bc)
    return model.logits(h)[:, 0]


def _select_rows(batch: PaddedBatchCache, keep: list) -> PaddedBatchCache:
    """Drop finished rows from a lockstep batch (batch-axis gather; pads stay valid)."""
    idx = mx.array(keep, dtype=mx.int32)
    for lc in batch.layers:
        lc.keys, lc.values = lc.keys[idx], lc.values[idx]
        lc.pad, lc.row_offset = lc.pad[idx], lc.row_offset[idx]
        lc.conv = [c[idx] for c in lc.conv]
    return batch


def logprob_summary(logits: mx.array, ids: Iterable[int], k: int = 8) -> dict:
    """Probabilities of the given token ids + top-k logprobs from fp32 logits [V]."""
    lp = logits.astype(mx.float32) - mx.logsumexp(logits.astype(mx.float32))
    top = mx.argpartition(-lp, k - 1)[:k]
    vals = lp[top]
    order = mx.argsort(-vals)
    top, vals = np.array(top[order]), np.array(vals[order])
    sel = np.array(lp[mx.array(list(ids))]) if ids else np.array([])
    return {"lp": {int(t): float(v) for t, v in zip(ids, sel)},
            "top": [[int(t), float(v)] for t, v in zip(top, vals)]}


@dataclass
class Row:
    meta: dict
    ids: list
    cache: Any = None
    gen: list = field(default_factory=list)
    seed: int = 0
    t0: float = 0.0
    opening: dict = field(default_factory=dict)
    finish: Optional[str] = None


def sample_token(logits_row: mx.array, seed: int, step: int, temperature: float) -> int:
    if temperature == 0:
        return int(mx.argmax(logits_row).item())
    key = mx.random.key((seed * 1_000_003 + step) % (1 << 63))
    return int(mx.random.categorical(logits_row.astype(mx.float32) / temperature, key=key).item())


class BatchedGenerator:
    """Continuous-batching generator.

    ``temperature=0`` is greedy. Per-row sampling keys depend only on (row seed, step), so a
    row's sample sequence does not depend on which other rows share its batch.
    ``on_finish(row)`` is called for every finished row; ``on_step(info)`` after every step.
    ``admit_ok()`` may veto admitting a new row (memory guard); it never stops running rows.
    """

    def __init__(self, model, batch_size: int = 16, max_new_tokens: int = 6144, temperature: float = 1.0,
                 eos: int = EOS, prefill_chunk: int = 2048, record_opening: bool = True,
                 on_finish: Optional[Callable] = None, on_step: Optional[Callable] = None,
                 admit_ok: Optional[Callable] = None, step_logits_hook: Optional[Callable] = None,
                 mode: str = "padded"):
        self.model = model
        self.mode = mode           # "padded": lockstep batch cache (fast); "rows": per-row positional loop
        self.B = batch_size
        self.max_new = max_new_tokens
        self.temperature = temperature
        self.eos = eos
        self.chunk = prefill_chunk
        self.record_opening = record_opening
        self.on_finish = on_finish
        self.on_step = on_step
        self.admit_ok = admit_ok or (lambda: True)
        self.step_logits_hook = step_logits_hook
        self.stats = {"decode_steps": 0, "decode_tokens": 0, "decode_s": 0.0, "prefill_tokens": 0, "prefill_s": 0.0}

    def _admit(self, row: Row):
        row.t0 = time.time()
        t0 = time.time()
        row.cache, logits = prefill(self.model, row.ids, self.chunk)
        self.stats["prefill_s"] += time.time() - t0
        self.stats["prefill_tokens"] += len(row.ids)
        if self.record_opening:
            row.opening["step1"] = logprob_summary(logits, [MESSAGE_MODEL])
        if self.step_logits_hook:
            self.step_logits_hook(row, 0, logits)
        tok = sample_token(logits, row.seed, 0, self.temperature)
        row.gen.append(tok)
        self._check_done(row)

    def _check_done(self, row: Row):
        if row.gen[-1] == self.eos:
            row.finish = "stop"
        elif len(row.gen) >= self.max_new:
            row.finish = "length"

    def run(self, rows: Iterable[Row]):
        queue = list(rows)
        active: list[Row] = []
        batch = None                      # PaddedBatchCache over `active` (padded mode)
        while queue or active:
            admitted = False
            while queue and len(active) < self.B and (not active or self.admit_ok()):
                row = queue.pop(0)
                self._admit(row)
                if row.finish:
                    self._done(row)
                else:
                    if self.mode == "padded" and batch is not None:
                        for r, rc in zip(active, batch.to_row_caches()):
                            r.cache = rc
                        batch = None
                    active.append(row)
                    admitted = True
            if not active:
                continue
            if self.mode == "padded" and (batch is None or admitted):
                batch = PaddedBatchCache.from_row_caches([r.cache for r in active])
                for r in active:
                    r.cache = None
            t0 = time.time()
            caches = batch if self.mode == "padded" else [r.cache for r in active]
            logits = decode_step(self.model, caches, [r.gen[-1] for r in active])
            mx.eval(logits)
            for i, row in enumerate(active):
                step = len(row.gen)
                if self.step_logits_hook:
                    self.step_logits_hook(row, step, logits[i])
                if self.record_opening and step == 1:
                    from_mm = row.gen[0] == MESSAGE_MODEL
                    row.opening["step2"] = logprob_summary(logits[i], [CONTENT_THINKING, CONTENT_TEXT])
                    row.opening["step2"]["after_message_model"] = from_mm
                row.gen.append(sample_token(logits[i], row.seed, step, self.temperature))
                self._check_done(row)
            self.stats["decode_steps"] += 1
            self.stats["decode_tokens"] += len(active)
            self.stats["decode_s"] += time.time() - t0
            keep = [i for i, row in enumerate(active) if not row.finish]
            for row in active:
                if row.finish:
                    self._done(row)
            if self.mode == "padded" and len(keep) < len(active):
                if keep:
                    batch = _select_rows(batch, keep)
                else:
                    batch = None
            active = [active[i] for i in keep]
            if self.on_step:
                self.on_step({"active": len(active), "queued": len(queue), **self.stats})

    def _done(self, row: Row):
        row.cache = None
        if self.on_finish:
            self.on_finish(row)
