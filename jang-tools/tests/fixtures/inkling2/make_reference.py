"""Generate the Inkling2 torch-reference fixtures used by tests/test_inkling2_runtime.py.

Runs the vendor reference (transformers main @42efcfde, `transformers.models.inkling2`)
on TINY random-weight configs at fp32 and writes `reference.npz` next to this file.
The jang-tools venv pins transformers 5.7.0, which has no inkling2, so this script
runs from a throwaway venv instead:

    uv venv --python 3.13 /tmp/tfref
    VIRTUAL_ENV=/tmp/tfref uv pip install torch==2.11.0 numpy \
        "transformers @ git+https://github.com/huggingface/transformers@42efcfde46e668067a74bbd439d33f107b4a7c6c"
    /tmp/tfref/bin/python jang-tools/tests/fixtures/inkling2/make_reference.py

What is stored:
  * every weight under its ORIGINAL CHECKPOINT name (`model.llm.*`, `model.visual.*`),
    produced by inverting transformers' conversion mapping -- including the
    `Interleave(dim=1)` on `w13_weight` and the +1 offset on `attn_res.attn_queries`.
    The inversion is verified by saving those tensors as a checkpoint and loading
    them back through `from_pretrained` (transformers' own forward mapping); the
    script aborts unless every parameter round-trips bit-exactly.
  * submodule inputs/outputs captured with forward hooks during the one-shot
    forward (sliding + full attention, dynamic sconv, block attention residual,
    router, experts, activation, decoder layers, vision tower).
  * full-model logits (text-only and multimodal), one-shot, no cache.
  * the reference's own DynamicCache prefill+decode logits (sanity of the
    reference cache; NOT used as ground truth).
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import torch

from transformers.models.inkling2.configuration_inkling2 import Inkling2Config
from transformers.models.inkling2.modeling_inkling2 import (
    Inkling2ForConditionalGeneration,
)

OUT = Path(__file__).with_name("reference.npz")
torch.manual_seed(0)
torch.set_default_dtype(torch.float32)

# ── tiny config ─────────────────────────────────────────────────────────────
# Choices that make mistakes visible:
#   layer 0 FULL (attention_input is None path, q=k=v=embeddings), layer 3 FULL at
#   a block boundary, layer 5 FULL off-boundary; block size 3 -> boundaries 0,3,6.
#   sliding window 8 != full rel_extent 12, so the two extents cannot be swapped.
#   log_scaling_n_floor 5 + alpha 0.5 so positions >= 4 are scaled strongly.
#   softcaps / clip thresholds sit inside the value range so they are active.
LAYER_TYPES = ["hybrid", "hybrid_sliding", "hybrid_sliding", "hybrid",
               "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid_sliding"]
TEXT = dict(
    vocab_size=96, unpadded_vocab_size=90, hidden_size=64, num_hidden_layers=8,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
    sliding_window_size=8, d_rel=4, rel_extent=12,
    log_scaling_n_floor=5, log_scaling_alpha=0.5,
    layer_types=LAYER_TYPES, rms_norm_eps=1e-6, conv_kernel_size=4,
    moe_intermediate_size=24, n_routed_experts=8, num_experts_per_tok=3,
    route_scale=2.5, qk_l2_clip_threshold=4.5, rel_l2_clip_threshold=1.8,
    n_layers_per_attn_res_block=3, mlp_gate_softcap=2.0, mlp_up_softcap=3.0,
    final_logit_softcapping=1.5, eos_token_id=1,
)
VISION = dict(
    hidden_size=32, num_hidden_layers=2, num_attention_heads=4, patch_size=2,
    spatial_merge_size=2, posemb_grid_size=4, projection_hidden_dim=48,
    text_hidden_size=64, mlp_ratio=2.0, layer_norm_eps=1e-5,
)
IMAGE_TOKEN = 91
# Submodule captures: full@boundary-without-attention_input (0), sliding (1),
# full@boundary (3), full off-boundary (5), sliding@boundary (6).
CAPTURE_LAYERS = (0, 1, 3, 5, 6)


def build_config() -> Inkling2Config:
    cfg = Inkling2Config(text_config=TEXT, vision_config=VISION, image_token_id=IMAGE_TOKEN)
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"
    return cfg


def randomize(model: torch.nn.Module) -> None:
    g = torch.Generator().manual_seed(1234)

    def n(shape, std=1.0, mean=0.0):
        return torch.randn(shape, generator=g) * std + mean

    with torch.no_grad():
        for name, p in list(model.named_parameters()) + list(model.named_buffers()):
            if "inv_freq" in name:
                continue
            s = tuple(p.shape)
            if name.endswith(("layernorm.weight", "norm.weight", "embed_norm.weight")) or (
                "layernorm" in name and name.endswith("weight")
            ):
                v = n(s, 0.2, 1.0)
            elif "layernorm" in name and name.endswith("bias"):
                v = n(s, 0.1)
            elif name.endswith("l2_clip.scale"):
                v = n(s, 0.3, 1.0)
            elif name.endswith(".query"):
                v = n(s, 1.0)
            elif name.endswith("e_score_correction_bias"):
                v = n(s, 0.05)
            elif name.endswith(("static_weight", "conv1d.weight")):
                v = n(s, 0.3)
            elif name.endswith("rel_logits_proj.proj"):
                v = n(s, 0.5)
            elif name.endswith(("gate_up_proj", "down_proj")) and "experts" in name:
                v = n(s, 1.0 / math.sqrt(s[-1]) * 2.0)
            elif name.endswith(("lambda_1", "lambda_2")):
                v = n(s, 0.05, 0.3)
            elif name.endswith(("class_embedding", "cls_position_embedding")):
                v = n(s, 0.5)
            elif name.endswith("embed_tokens.weight") or "position_embedding" in name:
                v = n(s, 1.0)
            elif name.endswith("bias"):
                v = n(s, 0.05)
            elif p.ndim == 2:
                v = n(s, 1.0 / math.sqrt(s[-1]))
            else:
                raise RuntimeError(f"no init rule for {name} {s}")
            p.copy_(v.to(p.dtype))


# ── reverse of transformers' conversion mapping (HF name -> checkpoint name) ──

def interleave_rows(x: torch.Tensor) -> torch.Tensor:
    """Inverse of transformers `Interleave(dim=1)`: [E, 2I, H] chunked -> row-interleaved."""
    E, two_i, H = x.shape
    return x.reshape(E, 2, two_i // 2, H).transpose(1, 2).reshape(E, two_i, H).contiguous()


_ATTN_LEAF = {"q_proj": "wq_du", "k_proj": "wk_dv", "v_proj": "wv_dv", "r_proj": "wr_du",
              "o_proj": "wo_ud", "gate_proj": "gate_attn", "sink_proj": "attn_sink_proj"}


def to_checkpoint_name(name: str, t: torch.Tensor) -> tuple[str, torch.Tensor]:
    if name == "lm_head.weight":
        return "model.llm.unembed.weight", t
    if name.startswith("model.language_model."):
        x = name[len("model.language_model."):]
        x = x.replace("embed_tokens.embed_norm.", "embed_norm.")
        x = x.replace("embed_tokens.weight", "embed.weight")
        x = x.replace("final_input.query", "attn_res.output_query")
        m = re.match(r"layers\.(\d+)\.attention_input\.query$", x)
        if m:
            return f"model.llm.attn_res.attn_queries.{int(m.group(1)) - 1}", t
        m = re.match(r"layers\.(\d+)\.mlp_input\.query$", x)
        if m:
            return f"model.llm.attn_res.mlp_queries.{m.group(1)}", t
        x = x.replace("post_attention_layernorm", "mlp_norm")
        x = x.replace("input_layernorm", "attn_norm")
        x = re.sub(r"(q|k|v)_attn_norm", r"\1_input_norm", x)
        x = x.replace("post_attention_convolution.conv1d.weight", "attn_sconv.weight")
        x = x.replace("post_mlp_convolution.conv1d.weight", "mlp_sconv.weight")
        x = x.replace("sconv.conv1d.weight", "sconv.weight")
        x = x.replace("sconv.static_weight", "sconv.static_w")
        x = x.replace("sconv.weight_proj.weight", "sconv.weight_proj")
        for hf, ck in _ATTN_LEAF.items():
            x = x.replace(f"self_attn.{hf}.", f"self_attn.{ck}.")
        x = x.replace("self_attn.", "attn.")
        if x.endswith("mlp.experts.gate_up_proj"):
            return "model.llm." + x.replace("gate_up_proj", "w13_weight"), interleave_rows(t)
        if x.endswith("mlp.experts.down_proj"):
            return "model.llm." + x.replace("down_proj", "w2_weight"), t
        x = x.replace("mlp.gate.e_score_correction_bias", "mlp.gate.bias")
        return "model.llm." + x, t
    if name.startswith("model.vision_tower."):
        x = name[len("model.vision_tower."):]
        x = x.replace("merger.linear_1.", "proj_in.").replace("merger.linear_2.", "proj_out.")
        if x.startswith(("proj_in.", "proj_out.")):
            return "model.visual." + x, t
        x = x.replace("embeddings.position_embedding.weight", "embeddings.position_embedding")
        x = x.replace("pre_layernorm.", "ln_pre.")
        x = x.replace("layernorm_before.", "ln_1.").replace("layernorm_after.", "ln_2.")
        x = x.replace("mlp.fc1.", "mlp.c_fc.").replace("mlp.fc2.", "mlp.c_proj.")
        x = x.replace("lambda_1", "ls_1.gamma").replace("lambda_2", "ls_2.gamma")
        return "model.visual.backbone." + x, t
    raise RuntimeError(f"unmapped {name}")


def checkpoint_state(model) -> dict[str, torch.Tensor]:
    sd = {k: v for k, v in model.state_dict().items() if "inv_freq" not in k}
    out = {}
    for k, v in sd.items():
        ck, t = to_checkpoint_name(k, v.detach().clone())
        assert ck not in out, ck
        out[ck] = t
    return out


def verify_roundtrip(cfg, model, ck: dict[str, torch.Tensor]) -> None:
    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory() as d:
        save_file({k: v.contiguous() for k, v in ck.items()}, os.path.join(d, "model.safetensors"))
        cfg.save_pretrained(d)
        loaded = Inkling2ForConditionalGeneration.from_pretrained(d, dtype=torch.float32)
    a = {k: v for k, v in model.state_dict().items() if "inv_freq" not in k}
    b = {k: v for k, v in loaded.state_dict().items() if "inv_freq" not in k}
    assert set(a) == set(b), (set(a) ^ set(b))
    bad = [k for k in a if not torch.equal(a[k], b[k])]
    assert not bad, f"conversion round-trip mismatch: {bad[:5]}"
    print(f"checkpoint-name round trip OK ({len(a)} tensors)")


# ── hooks ───────────────────────────────────────────────────────────────────

def to_np(x):
    return x.detach().float().cpu().numpy()


def main() -> None:
    cfg = build_config()
    model = Inkling2ForConditionalGeneration(cfg).eval()
    randomize(model)
    ck = checkpoint_state(model)
    verify_roundtrip(cfg, model, ck)

    fx: dict[str, np.ndarray] = {}
    for k, v in ck.items():
        fx["w/" + k] = to_np(v)

    lm = model.model.language_model
    caps: dict[str, np.ndarray] = {}
    hooks = []

    def hook(prefix, fn):
        def h(mod, args, kwargs, out):
            fn(prefix, args, kwargs, out)
        return h

    def cap_attn(p, args, kw, out):
        caps[p + "/hidden_states"] = to_np(kw["hidden_states"])
        if "key_hidden_states" in kw:
            caps[p + "/key_hidden_states"] = to_np(kw["key_hidden_states"])
            caps[p + "/value_hidden_states"] = to_np(kw["value_hidden_states"])
        caps[p + "/position_ids"] = kw["position_ids"].cpu().numpy()
        caps[p + "/out"] = to_np(out[0])

    def cap_dyn(p, args, kw, out):
        caps[p + "/hidden_states"] = to_np(args[0])
        caps[p + "/dynamic_input"] = to_np(args[1])
        caps[p + "/out"] = to_np(out)

    def cap_conv(p, args, kw, out):
        caps[p + "/in"] = to_np(args[0] if args else kw["hidden_states"])
        caps[p + "/out"] = to_np(out)

    def cap_res(p, args, kw, out):
        caps[p + "/block_states"] = to_np(args[0])
        caps[p + "/partial"] = to_np(args[1])
        caps[p + "/out"] = np.stack([to_np(o) for o in out], axis=0)

    def cap_router(p, args, kw, out):
        caps[p + "/in"] = to_np(args[0])
        caps[p + "/logits"] = to_np(out[0])
        w, idx = out[1], out[2]
        order = torch.argsort(idx, dim=-1)        # sorted=False in the reference
        caps[p + "/indices"] = torch.gather(idx, 1, order).cpu().numpy()
        caps[p + "/weights"] = to_np(torch.gather(w, 1, order))

    def cap_experts(p, args, kw, out):
        caps[p + "/hidden"] = to_np(args[0])
        caps[p + "/indices"] = args[1].cpu().numpy()
        caps[p + "/weights"] = to_np(args[2])
        caps[p + "/out"] = to_np(out)

    def cap_act(p, args, kw, out):
        caps[p + "/gate"] = to_np(args[0])
        caps[p + "/up"] = to_np(args[1])
        caps[p + "/out"] = to_np(out)

    def cap_layer(p, args, kw, out):
        hs = args[0] if args else kw["hidden_states"]
        bs = args[1] if len(args) > 1 else kw["block_states"]
        caps[p + "/hidden_states"] = to_np(hs)
        caps[p + "/block_states"] = to_np(bs)
        caps[p + "/out"] = to_np(out)

    act_seen = set()

    def cap_act_once(p, args, kw, out):
        # Experts call act_fn once per hit expert; keep the first call per layer.
        if p in act_seen:
            return
        act_seen.add(p)
        cap_act(p, args, kw, out)

    for i, layer in enumerate(lm.layers):
        if i not in CAPTURE_LAYERS:
            continue
        P = f"L{i}"
        hooks.append(layer.register_forward_hook(hook(P, cap_layer), with_kwargs=True))
        hooks.append(layer.self_attn.register_forward_hook(hook(P + ".attn", cap_attn), with_kwargs=True))
        if LAYER_TYPES[i] == "hybrid":
            hooks.append(layer.self_attn.k_sconv.register_forward_hook(hook(P + ".k_sconv", cap_dyn), with_kwargs=True))
            hooks.append(layer.self_attn.v_sconv.register_forward_hook(hook(P + ".v_sconv", cap_dyn), with_kwargs=True))
        else:
            hooks.append(layer.self_attn.k_sconv.register_forward_hook(hook(P + ".k_sconv", cap_conv), with_kwargs=True))
        hooks.append(layer.post_attention_convolution.register_forward_hook(hook(P + ".attn_sconv", cap_conv), with_kwargs=True))
        hooks.append(layer.post_mlp_convolution.register_forward_hook(hook(P + ".mlp_sconv", cap_conv), with_kwargs=True))
        if layer.attention_input is not None:
            hooks.append(layer.attention_input.register_forward_hook(hook(P + ".attention_input", cap_res), with_kwargs=True))
        hooks.append(layer.mlp_input.register_forward_hook(hook(P + ".mlp_input", cap_res), with_kwargs=True))
        hooks.append(layer.mlp.gate.register_forward_hook(hook(P + ".router", cap_router), with_kwargs=True))
        hooks.append(layer.mlp.experts.register_forward_hook(hook(P + ".experts", cap_experts), with_kwargs=True))
        hooks.append(layer.mlp.experts.act_fn.register_forward_hook(hook(P + ".act", cap_act_once), with_kwargs=True))
    hooks.append(lm.final_input.register_forward_hook(hook("final_input", cap_res), with_kwargs=True))

    # Text batch: B=2, T=47 (prime: no chunk size / window / extent / block divides it).
    T = 47
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(2, TEXT["unpadded_vocab_size"], (2, T), generator=g)
    ids[ids == IMAGE_TOKEN] = 5
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()
    fx["text/input_ids"] = ids.numpy()
    fx["text/logits"] = to_np(out.logits)
    for k, v in caps.items():
        fx["cap/" + k] = v

    # Causality sanity of the reference itself: logits at t must not see t+1.
    with torch.no_grad():
        ids2 = ids.clone()
        ids2[:, 30:] = (ids2[:, 30:] + 3) % TEXT["unpadded_vocab_size"]
        out2 = model(input_ids=ids2, use_cache=False)
    leak = (out.logits[:, :30] - out2.logits[:, :30]).abs().max().item()
    # Not bit-exact: the expert loop's index_add_ order changes with the batch.
    assert leak < 1e-4, f"reference leaks future tokens: {leak}"
    print(f"reference causality check: max |delta logits[:30]| = {leak:.2e} (fp32 noise)")

    # Clip / softcap activity report (are the nonlinearities exercised?)
    a = lm.layers[1].self_attn
    hs = torch.from_numpy(caps["L1.attn/hidden_states"])
    qn = torch.linalg.vector_norm(
        a.q_proj(hs).view(2, T, 4, 16).float() * a.q_l2_clip.scale, dim=-1)
    print("L1 q clipped fraction", (qn > TEXT["qk_l2_clip_threshold"]).float().mean().item())
    rn = torch.linalg.vector_norm(a.r_proj(hs).view(2, T, 4, 4) * a.rel_l2_clip.scale, dim=-1)
    print("L1 rel clipped fraction", (rn > TEXT["rel_l2_clip_threshold"]).float().mean().item())
    gate = torch.from_numpy(caps["L1.act/gate"])
    print("L1 |gate|>softcap fraction", (gate.abs() > TEXT["mlp_gate_softcap"]).float().mean().item())
    print("logit |l|>1 fraction", (out.logits.abs() > 1.0).float().mean().item())

    # The reference's own cache: prefill 17 then single-token decode (diagnostic only).
    with torch.no_grad():
        o = model(input_ids=ids[:, :17], use_cache=True)
        cache = o.past_key_values if hasattr(o, "past_key_values") and o.past_key_values is not None else o.cache
        steps = [o.logits[:, -1]]
        for t in range(17, T):
            o = model(input_ids=ids[:, t:t + 1], cache=cache, use_cache=True)
            cache = o.cache
            steps.append(o.logits[:, -1])
    ref_cached = torch.stack(steps, 1)
    dd = (ref_cached - out.logits[:, 16:]).abs().max().item()
    fx["text/ref_cached_decode_logits"] = to_np(ref_cached)
    print(f"reference DynamicCache prefill17+decode vs one-shot: max abs {dd:.3e}")

    # ── multimodal: 2 images, LM-token grids (1,2,3) and (1,1,2) -> 6 + 2 image tokens
    grid = torch.tensor([[1, 2, 3], [1, 1, 2]])
    n_img_tok = int(grid.prod(-1).sum())
    side = VISION["patch_size"] * VISION["spatial_merge_size"]
    pix = torch.rand((n_img_tok, side, side, 3), generator=g) * 2 - 1
    mm_ids = torch.randint(2, TEXT["unpadded_vocab_size"], (1, 21), generator=g)
    mm_ids[mm_ids == IMAGE_TOKEN] = 5
    mm_ids[0, 3:9] = IMAGE_TOKEN
    mm_ids[0, 14:16] = IMAGE_TOKEN
    with torch.no_grad():
        feats = model.model.get_image_features(pix, grid, return_dict=True)
        vis_last = feats.last_hidden_state
        mm = model(input_ids=mm_ids, pixel_values=pix, image_grid_thw=grid, use_cache=False)
    fx["mm/pixel_values"] = to_np(pix)
    fx["mm/image_grid_thw"] = grid.numpy()
    fx["mm/input_ids"] = mm_ids.numpy()
    fx["mm/image_features"] = to_np(torch.cat(feats.pooler_output))
    fx["mm/vision_last_hidden"] = to_np(vis_last)
    fx["mm/logits"] = to_np(mm.logits)

    # ── MXFP8 dequant, exhaustive: every e4m3 code x every e8m0 byte, through
    # transformers' own `Fp8Dequantize._dequantize_one`. Two scale paths exist:
    # raw uint8 bytes (2**(b-127) in fp32, byte 255 -> inf) and the
    # float8_e8m0fnu view the ue8m0 quantizer makes (byte 255 -> NaN).
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize
    codes = torch.arange(256, dtype=torch.uint8).repeat(256, 1)               # [256 scales, 256 codes]
    sbytes = torch.arange(256, dtype=torch.uint8)[:, None].repeat(1, 8)       # 8 blocks of 32 per row
    q8 = codes.view(torch.float8_e4m3fn)
    dq = Fp8Dequantize(None)
    for tag, sc in (("u8", sbytes), ("e8m0", sbytes.view(torch.float8_e8m0fnu))):
        for odt in (torch.float32, torch.bfloat16):
            out = dq._dequantize_one(q8, sc, output_dtype=odt)
            fx[f"mxfp8/{tag}/{str(odt).split('.')[-1]}"] = out.float().numpy()

    meta = {"text_config": TEXT, "vision_config": VISION, "image_token_id": IMAGE_TOKEN,
            "model_type": "inkling2",
            "reference": "transformers@42efcfde46e668067a74bbd439d33f107b4a7c6c"}
    fx["config_json"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez_compressed(OUT, **fx)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB, {len(fx)} arrays)")


if __name__ == "__main__":
    main()
