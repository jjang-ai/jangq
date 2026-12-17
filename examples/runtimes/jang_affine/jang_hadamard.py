"""Runtime bridge for JANG affine bundles stored in a Hadamard-rotated basis.

Prism's Bonsai 2 packs (and JANG bundles repacked from them) keep every
language-model matrix in a blockwise Hadamard-rotated basis: the rotation was
folded into the ternary weights offline, so the runtime must apply the
matching transform to the *activations*:

    forward module (Linear):   y = qmm(H(signs * x), W_rot)
    inverse module (Embedding): e = signs * H(dequant(W_rot)[ids])

``H`` is the normalized Sylvester-Walsh-Hadamard transform over blocks of
``block_size`` along the last axis, ``signs`` is a per-input-column +-1
vector stored as ``<module>.signs`` in the bundle. A plain affine loader that
skips the transform returns wrong output silently, so bundles declare the
contract in ``config.json["hadamard"]`` and this module fails closed when any
declared module or sign vector is missing.

The compute mirrors Prism's reference runtime exactly (float32 transform,
cast back to the activation dtype).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import mlx.core as mx
import mlx.nn as nn

SUPPORTED_BLOCKS = (512, 1024, 2048, 4096)
CONTRACT = "prism.hadamard.v1"
TRANSFORM = "normalized-sylvester-walsh-hadamard"


class HadamardSpec:
    __slots__ = ("block_size", "forward", "inverse", "compute_dtype")

    def __init__(self, block_size: int, forward: list[str], inverse: list[str], compute_dtype):
        self.block_size = block_size
        self.forward = forward
        self.inverse = inverse
        self.compute_dtype = compute_dtype

    @property
    def modules(self) -> list[str]:
        return list(self.forward) + list(self.inverse)


def hadamard_spec_from_config(
    config: Mapping[str, Any] | None,
    jang_config: Mapping[str, Any] | None = None,
) -> HadamardSpec | None:
    """Return the declared Hadamard contract, or None for ordinary bundles."""
    raw = None
    for owner in (config, jang_config):
        if isinstance(owner, Mapping) and isinstance(owner.get("hadamard"), Mapping):
            raw = owner["hadamard"]
            break
    if raw is None:
        return None
    if raw.get("contract") != CONTRACT:
        raise ValueError(f"unsupported Hadamard contract {raw.get('contract')!r}")
    if raw.get("transform", TRANSFORM) != TRANSFORM:
        raise ValueError(f"unsupported Hadamard transform {raw.get('transform')!r}")
    if raw.get("axis", "input-last-dimension") != "input-last-dimension":
        raise ValueError("unsupported Hadamard axis")
    if raw.get("sign_mode", "explicit") != "explicit":
        raise ValueError("Hadamard bundles must carry explicit sign vectors")
    block = int(raw.get("block_size", 0) or 0)
    if block not in SUPPORTED_BLOCKS:
        raise ValueError(f"unsupported Hadamard block size {block}")
    forward = [str(p) for p in raw.get("forward_modules", [])]
    inverse = [str(p) for p in raw.get("inverse_modules", [])]
    if not forward and not inverse:
        raise ValueError("Hadamard contract declares no modules")
    if set(forward) & set(inverse):
        raise ValueError("Hadamard forward/inverse manifests overlap")
    dtype_name = str(raw.get("compute_dtype", "float32"))
    compute_dtype = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}.get(dtype_name)
    if compute_dtype is None:
        raise ValueError(f"unsupported Hadamard compute dtype {dtype_name!r}")
    return HadamardSpec(block, forward, inverse, compute_dtype)


def hadamard_activation(x: mx.array, block: int, signs: mx.array, *, inverse: bool = False, compute_dtype=mx.float32) -> mx.array:
    """Apply ``H(signs*x)`` (forward) or ``signs*H(x)`` (inverse) blockwise."""
    shape, dtype = x.shape, x.dtype
    if shape[-1] % block:
        raise ValueError(f"Hadamard block {block} does not divide activation width {shape[-1]}")
    x = x.astype(compute_dtype)
    s = signs.astype(compute_dtype)
    if not inverse:
        x = x * s
    x = mx.hadamard_transform(x.reshape(-1, block), scale=1 / math.sqrt(block)).reshape(shape)
    if inverse:
        x = x * s
    return x.astype(dtype)


class HadamardQuantizedLinear(nn.QuantizedLinear):
    """QuantizedLinear whose input is rotated into the stored weight basis."""

    def __call__(self, x):
        x = hadamard_activation(x, self.hadamard_block, self.signs, compute_dtype=self.hadamard_compute_dtype)
        return super().__call__(x)


class HadamardQuantizedEmbedding(nn.QuantizedEmbedding):
    """QuantizedEmbedding whose rows are rotated back into the model basis."""

    def __call__(self, x):
        out = super().__call__(x)
        return hadamard_activation(out, self.hadamard_block, self.signs, inverse=True, compute_dtype=self.hadamard_compute_dtype)

    def as_linear(self, x):
        raise NotImplementedError("Hadamard-rotated embeddings cannot serve as a tied output head")


def _resolve(model, path: str):
    parts = path.split(".")
    parent = model
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    leaf = parts[-1]
    child = parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf)
    return parent, leaf, child


def _wrap(module: nn.Module, cls, block: int, width: int, compute_dtype) -> nn.Module:
    """Rebuild ``module`` as ``cls`` without re-materializing its weights."""
    new = cls.__new__(cls)
    nn.Module.__init__(new)
    for attr in ("group_size", "bits", "mode", "num_embeddings", "dims"):
        if hasattr(module, attr):
            setattr(new, attr, getattr(module, attr))
    for key, value in module.items():
        new[key] = value
    new.hadamard_block = block
    new.hadamard_compute_dtype = compute_dtype
    # Placeholder that can never pass verification: loaded signs are +-1.
    new.signs = mx.zeros((width,), dtype=mx.float32)
    new.freeze()
    return new


def install_hadamard_modules(model, spec: HadamardSpec) -> int:
    """Swap declared quantized modules for their Hadamard-aware subclasses."""
    installed = 0
    for path in spec.forward:
        parent, leaf, child = _resolve(model, path)
        if not isinstance(child, nn.QuantizedLinear):
            raise RuntimeError(f"Hadamard forward module {path!r} is {type(child).__name__}, not QuantizedLinear")
        width = child.scales.shape[-1] * child.group_size
        if width % spec.block_size:
            raise RuntimeError(f"Hadamard module {path!r} width {width} not divisible by block {spec.block_size}")
        wrapped = _wrap(child, HadamardQuantizedLinear, spec.block_size, width, spec.compute_dtype)
        if leaf.isdigit():
            parent[int(leaf)] = wrapped
        else:
            setattr(parent, leaf, wrapped)
        installed += 1
    for path in spec.inverse:
        parent, leaf, child = _resolve(model, path)
        if not isinstance(child, nn.QuantizedEmbedding):
            raise RuntimeError(f"Hadamard inverse module {path!r} is {type(child).__name__}, not QuantizedEmbedding")
        width = child.scales.shape[-1] * child.group_size
        if width % spec.block_size:
            raise RuntimeError(f"Hadamard module {path!r} width {width} not divisible by block {spec.block_size}")
        wrapped = _wrap(child, HadamardQuantizedEmbedding, spec.block_size, width, spec.compute_dtype)
        if leaf.isdigit():
            parent[int(leaf)] = wrapped
        else:
            setattr(parent, leaf, wrapped)
        installed += 1
    return installed


def verify_hadamard_signs_loaded(model, spec: HadamardSpec) -> int:
    """Fail closed unless every declared module received a +-1 sign vector."""
    checked = 0
    bad: list[str] = []
    for path in spec.modules:
        _, _, child = _resolve(model, path)
        signs = getattr(child, "signs", None)
        if signs is None or not isinstance(child, (HadamardQuantizedLinear, HadamardQuantizedEmbedding)):
            bad.append(f"{path}: not a Hadamard module after load")
            continue
        ok = mx.all((signs == 1) | (signs == -1)).item()
        if not ok:
            bad.append(f"{path}: signs are not all +-1 (missing from shards?)")
            continue
        checked += 1
    if bad:
        raise RuntimeError(
            "JANG Hadamard bundle failed sign verification for "
            f"{len(bad)}/{len(spec.modules)} modules: {bad[:5]}"
        )
    return checked
