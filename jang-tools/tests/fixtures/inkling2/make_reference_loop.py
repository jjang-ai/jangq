"""Generate the Inkling2 Mini (``inkling2_loop``) torch-reference fixture for tests/test_inkling2_loop_runtime.py.

Reference: transformers PR #51050 "Add Inkling2 Mini", head 6173a2f679ff4ed393afc499aefc569da7e68bc1
(open, not merged). Runs from a throwaway venv (NOT the @42efcfde one used for Inkling2 Small):

    uv venv --python 3.13 /tmp/tfloop
    VIRTUAL_ENV=/tmp/tfloop uv pip install torch==2.11.0 numpy safetensors \
        "transformers @ git+https://github.com/huggingface/transformers@6173a2f679ff4ed393afc499aefc569da7e68bc1"
    /tmp/tfloop/bin/python jang-tools/tests/fixtures/inkling2/make_reference_loop.py

The reference model is built by the PR's OWN loader: random weights are written as
an original-format checkpoint (native names; experts as ModelOpt NVFP4 codes +
e4m3 block scales + amax/denominator on most layers and MXFP8 on the last two;
split middle_cycle_cross_pass_[kv_]queries; controllers.*; a padded unembed;
fake native-drafter tensors) and loaded with ``from_pretrained`` (which runs
Inkling2LoopDequantizeExperts, Interleave(dim=1), Inkling2LoopMergeMessageQueries,
Inkling2UnpadVocab). The script fails unless every parameter loads and every
non-expert parameter round-trips bit-exactly. Writes ``reference_loop.npz``.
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

from transformers.core_model_loading import Inkling2LoopDequantizeExperts
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

OUT = Path(__file__).with_name("reference_loop.npz")
torch.set_grad_enabled(False)

# Tiny loop config. 11 layers, attn-res block 2, loop layers [2, 8) x 3 passes, post-loop 8..10.
# Loop boundaries 2, 4, 6 -> previous_block_states = [h4, h6] (2 completed blocks + partial),
# so a wrong slice of the previous pass's block states is visible (Mini itself has only [h12]).
# Full layers 0 (pre, no attention_input), 3 (loop, in-block), 4 (loop, boundary), 9 (post).
LAYER_TYPES = ["hybrid", "hybrid_sliding", "hybrid_sliding", "hybrid", "hybrid", "hybrid_sliding",
               "hybrid_sliding", "hybrid_sliding", "hybrid_sliding", "hybrid", "hybrid_sliding"]
MXFP8_LAYERS = (9, 10)
TEXT = dict(
    vocab_size=96, unpadded_vocab_size=90, hidden_size=64, num_hidden_layers=11,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
    sliding_window_size=8, d_rel=4, rel_extent=12, log_scaling_n_floor=5, log_scaling_alpha=0.5,
    layer_types=LAYER_TYPES, rms_norm_eps=1e-6, conv_kernel_size=4,
    moe_intermediate_size=32, n_routed_experts=8, num_experts_per_tok=3, route_scale=2.5,
    qk_l2_clip_threshold=4.5, rel_l2_clip_threshold=1.8, n_layers_per_attn_res_block=2,
    mlp_gate_softcap=2.0, mlp_up_softcap=3.0, final_logit_softcapping=1.5, eos_token_id=1,
    loop_config={"core_start": 2, "core_end": 8, "num_passes": 3, "gate_rank": 8, "is_varloop": False},
)
VISION = dict(model_type="inkling2_vision", hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
              patch_size=2, spatial_merge_size=2, posemb_grid_size=4, projection_hidden_dim=48,
              text_hidden_size=64, mlp_ratio=2.0, layer_norm_eps=1e-5)
IMAGE_TOKEN = 91
DRAFTER = {"layers.0.self_attn.q_proj.weight": (48, 64), "layers.0.self_attn.k_proj_ctx.weight": (32, 64),
           "markov_head.markov_w1.weight": (96, 16), "markov_head.rnn_proj.bias": (24,),
           "mask_embed": (64,), "fuse_weight": (4, 4), "norm.weight": (64,)}
CAPTURE = (0, 1, 2, 3, 4, 7, 8, 9)
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)


def build_config():
    cfg = Inkling2LoopConfig(text_config=TEXT, vision_config=VISION, image_token_id=IMAGE_TOKEN)
    for c in (cfg, cfg.text_config, cfg.vision_config):
        c._attn_implementation = "eager"
    cfg.text_config._experts_implementation = "eager"
    return cfg


def randomize(model, g):
    def n(shape, std=1.0, mean=0.0):
        return torch.randn(shape, generator=g) * std + mean
    for name, p in list(model.named_parameters()) + list(model.named_buffers()):
        if "inv_freq" in name or "experts" in name:
            continue
        s = tuple(p.shape)
        if re.search(r"(layernorm|norm)\.weight$", name) or ("layernorm" in name and name.endswith("weight")):
            v = n(s, 0.2, 1.0)
        elif "layernorm" in name and name.endswith("bias"):
            v = n(s, 0.1)
        elif name.endswith("norm.scale"):
            v = n(s, 0.3, 1.0)
        elif name.endswith(".query"):
            v = n(s, 1.0)
        elif name.endswith("e_score_correction_bias"):
            v = n(s, 0.05)
        elif name.endswith(("static_weight", "conv1d.weight")):
            v = n(s, 0.3)
        elif name.endswith("relative_position_bias.proj"):
            v = n(s, 0.5)
        elif name.endswith(("forget_gate_proj.weight", "message_gate_proj.weight")):
            v = n(s, 0.6)          # tanh gates well inside (-1, 1) but far from 0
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
        p.data = v.to(p.dtype)


# ── HF (PR) name -> native checkpoint name ─────────────────────────────────

_LEAF = [("self_attn.q_proj.linear.", "attn.wq_du."), ("self_attn.q_proj.norm.", "attn.q_l2_clip."),
         ("self_attn.k_proj.linear.", "attn.wk_dv."), ("self_attn.v_proj.linear.", "attn.wv_dv."),
         ("self_attn.k_proj.sconv.conv1d.weight", "attn.k_sconv.weight"),
         ("self_attn.v_proj.sconv.conv1d.weight", "attn.v_sconv.weight"),
         ("self_attn.k_proj.sconv.static_weight", "attn.k_sconv.static_w"),
         ("self_attn.v_proj.sconv.static_weight", "attn.v_sconv.static_w"),
         ("self_attn.k_proj.sconv.weight_proj.weight", "attn.k_sconv.weight_proj"),
         ("self_attn.v_proj.sconv.weight_proj.weight", "attn.v_sconv.weight_proj"),
         ("self_attn.relative_position_bias.linear.", "attn.wr_du."),
         ("self_attn.relative_position_bias.norm.", "attn.rel_l2_clip."),
         ("self_attn.relative_position_bias.proj", "attn.rel_logits_proj.proj"),
         ("self_attn.o_proj.linear.", "attn.wo_ud."), ("self_attn.o_proj.gate_proj.", "attn.gate_attn."),
         ("self_attn.sink_proj.", "attn.attn_sink_proj."),
         ("post_attention_convolution.conv1d.weight", "attn_sconv.weight"),
         ("post_mlp_convolution.conv1d.weight", "mlp_sconv.weight"),
         ("post_attention_layernorm.", "mlp_norm."), ("input_layernorm.", "attn_norm."),
         ("q_input_layernorm.", "q_input_norm."), ("k_input_layernorm.", "k_input_norm."),
         ("v_input_layernorm.", "v_input_norm."),
         ("mlp.gate.e_score_correction_bias", "mlp.gate.bias")]
_GATES = {"q": "attn", "k": "k", "v": "v", "mlp": "mlp"}
_GLEAF = {"down_proj": "down_weight", "message_gate_proj": "gain_weight", "forget_gate_proj": "forget_weight"}


def to_ckpt(name: str) -> str:
    if name.startswith("model.vision_tower."):
        x = name[len("model.vision_tower."):]
        x = x.replace("merger.linear_1.", "proj_in.").replace("merger.linear_2.", "proj_out.")
        if x.startswith(("proj_in.", "proj_out.")):
            return "model.visual." + x
        x = x.replace("embeddings.position_embedding.weight", "embeddings.position_embedding")
        x = x.replace("pre_layernorm.", "ln_pre.").replace("layernorm_before.", "ln_1.").replace("layernorm_after.", "ln_2.")
        x = x.replace("mlp.fc1.", "mlp.c_fc.").replace("mlp.fc2.", "mlp.c_proj.")
        x = x.replace("lambda_1", "ls_1.gamma").replace("lambda_2", "ls_2.gamma")
        return "model.visual.backbone." + x
    x = name[len("model.language_model."):]
    if x == "embed_tokens.weight":
        return "model.llm.embed.weight"
    if x == "embed_tokens.embed_norm.weight":
        return "model.llm.embed_norm.weight"
    if x == "final_input.query":
        return "model.llm.attn_res.output_query"
    if x in ("norm.weight",):
        return "model.llm." + x
    m = re.match(r"layers\.(\d+)\.(.*)$", x)
    L, rest = int(m.group(1)), m.group(2)
    if rest == "attention_input.query":
        return f"model.llm.attn_res.attn_queries.{L - 1}"
    if rest == "mlp_input.query":
        return f"model.llm.attn_res.mlp_queries.{L}"
    m2 = re.match(r"(q|k|v|mlp)_message_gate\.(down_proj|message_gate_proj|forget_gate_proj)\.weight$", rest)
    if m2:
        return f"model.llm.layers.{L}.controllers.{_GATES[m2.group(1)]}.{_GLEAF[m2.group(2)]}"
    for a, b in _LEAF:
        if rest.startswith(a) or rest == a:
            rest = b + rest[len(a):]
            break
    return f"model.llm.layers.{L}." + rest


# ── expert quantization (checkpoint formats) ───────────────────────────────

def make_nvfp4(g, E, R, C):
    codes = torch.randint(0, 256, (E, R, C // 2), generator=g, dtype=torch.uint8)
    # e4m3 scale bytes 0x30..0x4F (0.5 .. ~3.75), positive and finite. Per-expert
    # factor amax/2688 sized so weights have std ~0.5/sqrt(fan_in) (|e2m1*s| ~ 4):
    # a well-conditioned model, so fp32 summation-order noise does not flip routing.
    sbytes = torch.randint(0x30, 0x50, (E, R, C // 16), generator=g, dtype=torch.uint8)
    amax = (torch.rand(E, generator=g) + 0.5) * 2688.0 * 0.5 / (4.0 * math.sqrt(C))
    den = torch.tensor([2688.0])
    return {"": codes, "_scale": sbytes.view(torch.float8_e4m3fn), "_amax": amax.float(),
            "_outer_scale_denominator": den}


def make_mxfp8(g, E, R, C):
    # e4m3 codes with exponent field 5..9 (|v| in [0.25, 4)), random sign/mantissa; no NaN codes.
    sign = torch.randint(0, 2, (E, R, C), generator=g, dtype=torch.uint8) << 7
    expo = torch.randint(5, 10, (E, R, C), generator=g, dtype=torch.uint8) << 3
    mant = torch.randint(0, 8, (E, R, C), generator=g, dtype=torch.uint8)
    codes = sign | expo | mant
    sbytes = torch.randint(121, 123, (E, R, C // 32), generator=g, dtype=torch.uint8)   # 2^-6 .. 2^-5
    return {"": codes.view(torch.float8_e4m3fn), "_scale": sbytes}


def to_np(x):
    return x.detach().float().cpu().numpy()


def raw_np(t: torch.Tensor) -> np.ndarray:
    if t.dtype in (torch.float8_e4m3fn,):
        return t.view(torch.uint8).numpy()
    return t.detach().cpu().numpy()


def main():
    g = torch.Generator().manual_seed(4321)
    cfg = build_config()
    tc = cfg.text_config
    proto = Inkling2LoopForConditionalGeneration(cfg).eval()
    randomize(proto, g)
    sd = {k: v for k, v in proto.state_dict().items() if "inv_freq" not in k}

    ck: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if ".mlp.experts." in k:
            continue
        if k == "lm_head.weight":
            pad = torch.randn((tc.vocab_size - v.shape[0], v.shape[1]), generator=g) * 3.0
            ck["model.llm.unembed.weight"] = torch.cat([v, pad])           # padded rows must be dropped
            continue
        if k == "model.language_model.message_input.query":
            ck["model.llm.middle_cycle_cross_pass_queries"] = v[:, [0, 3]].flatten(0, 1).contiguous()
            ck["model.llm.middle_cycle_cross_pass_kv_queries"] = v[:, 1:3].flatten(0, 1).contiguous()
            continue
        ck[to_ckpt(k)] = v.clone()
    E, I, H = tc.n_routed_experts, tc.moe_intermediate_size, tc.hidden_size
    for L in range(tc.num_hidden_layers):
        for leaf, (R, C) in (("w13_weight", (2 * I, H)), ("w2_weight", (H, I))):
            parts = make_mxfp8(g, E, R, C) if L in MXFP8_LAYERS else make_nvfp4(g, E, R, C)
            for suf, t in parts.items():
                ck[f"model.llm.layers.{L}.mlp.experts.{leaf}{suf}"] = t
    for k, shp in DRAFTER.items():
        ck[k] = torch.randn(shp, generator=g)

    from safetensors.torch import save_file
    with tempfile.TemporaryDirectory() as d:
        model_part = {k: v.contiguous() for k, v in ck.items() if k not in DRAFTER}
        save_file(model_part, os.path.join(d, "model.safetensors"))
        save_file({k: ck[k].contiguous() for k in DRAFTER}, os.path.join(d, "mtp.safetensors"))
        json.dump({"metadata": {}, "weight_map": {**{k: "model.safetensors" for k in model_part},
                                                   **{k: "mtp.safetensors" for k in DRAFTER}}},
                  open(os.path.join(d, "model.safetensors.index.json"), "w"))
        cfg.save_pretrained(d)
        model, info = Inkling2LoopForConditionalGeneration.from_pretrained(
            d, dtype=torch.float32, output_loading_info=True)
    model.eval()
    for c in (model.config, model.config.text_config, model.config.vision_config):
        c._attn_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    print("loading info:", {k: (len(v) if hasattr(v, "__len__") else v) for k, v in info.items()})
    assert not info["missing_keys"], info["missing_keys"]
    unexpected = set(info["unexpected_keys"])
    assert unexpected <= set(DRAFTER), unexpected - set(DRAFTER)
    lsd = model.state_dict()
    bad = [k for k in sd if ".mlp.experts." not in k and not torch.equal(sd[k], lsd[k])]
    assert not bad, f"non-expert round trip mismatch: {bad[:5]}"
    print(f"PR loader: all {len(lsd)} params loaded, non-expert params bit-exact, drafter keys unexpected (ignored)")

    fx: dict[str, np.ndarray] = {"w/" + k: raw_np(v) for k, v in ck.items()}
    fx["dtypes"] = np.frombuffer(json.dumps({k: str(v.dtype) for k, v in ck.items()}).encode(), np.uint8)

    lm = model.model.language_model
    fx["hf/message_input.query"] = to_np(lm.message_input.query)       # after the PR's merge op
    # dequantized experts as the PR loader produced them (fp32), for the MLX dequant comparison
    for L in (0, 3, 9):
        fx[f"deq/L{L}.gate_up_proj"] = to_np(lm.layers[L].mlp.experts.gate_up_proj)
        fx[f"deq/L{L}.down_proj"] = to_np(lm.layers[L].mlp.experts.down_proj)

    # ── hooks: every call (loop layers run 3x) ──
    caps: dict[str, np.ndarray] = {}
    calls: dict[str, int] = {}

    def tag(p):
        calls[p] = calls.get(p, 0) + 1
        return f"{p}#{calls[p] - 1}"

    def mk(prefix, fn):
        def hook(mod, args, kwargs, out):
            fn(tag(prefix), args, kwargs, out)
        return hook

    def lay(p, a, kw, out):
        caps[p + "/hidden_states"] = to_np(a[0])
        caps[p + "/block_states"] = to_np(a[1])
        msgs = a[2] if len(a) > 2 else kw.get("messages")
        if msgs is not None:
            caps[p + "/messages"] = to_np(msgs)
        caps[p + "/out"] = to_np(out)

    def attn(p, a, kw, out):
        caps[p + "/hidden_states"] = to_np(kw["hidden_states"])
        for k in ("key_hidden_states", "value_hidden_states"):
            if kw.get(k) is not None:
                caps[p + "/" + k] = to_np(kw[k])
        caps[p + "/out"] = to_np(out[0])

    def gate(p, a, kw, out):
        caps[p + "/h"] = to_np(a[0])
        caps[p + "/msg"] = to_np(a[1])
        caps[p + "/out"] = to_np(out)

    def msg_in(p, a, kw, out):
        caps[p + "/block_states"] = to_np(a[0])
        caps[p + "/partial"] = to_np(a[1])
        caps[p + "/idx"] = np.array(a[2])
        caps[p + "/out"] = to_np(out)

    def router(p, a, kw, out):
        caps[p + "/in"] = to_np(a[0])
        caps[p + "/logits"] = to_np(out[0])
        o = torch.argsort(out[2], dim=-1)
        caps[p + "/indices"] = torch.gather(out[2], 1, o).numpy()
        caps[p + "/weights"] = to_np(torch.gather(out[1], 1, o))

    def experts(p, a, kw, out):
        caps[p + "/hidden"] = to_np(a[0])
        caps[p + "/indices"] = a[1].numpy()
        caps[p + "/weights"] = to_np(a[2])
        caps[p + "/out"] = to_np(out)

    hooks = []
    for L in CAPTURE:
        layer = lm.layers[L]
        hooks.append(layer.register_forward_hook(mk(f"L{L}", lay), with_kwargs=True))
        hooks.append(layer.self_attn.register_forward_hook(mk(f"L{L}.attn", attn), with_kwargs=True))
        if tc.loop_layer_index_start <= L < tc.loop_layer_index_end:
            for gname in ("q", "k", "v", "mlp"):
                hooks.append(getattr(layer, f"{gname}_message_gate").register_forward_hook(
                    mk(f"L{L}.{gname}_gate", gate), with_kwargs=True))
        if L in (3, 9):
            hooks.append(layer.mlp.gate.register_forward_hook(mk(f"L{L}.router", router), with_kwargs=True))
            hooks.append(layer.mlp.experts.register_forward_hook(mk(f"L{L}.experts", experts), with_kwargs=True))
    hooks.append(lm.message_input.register_forward_hook(mk("message_input", msg_in), with_kwargs=True))

    T = 47
    ids = torch.randint(2, tc.unpadded_vocab_size, (2, T), generator=g)
    ids[ids == IMAGE_TOKEN] = 5
    out = model(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()
    print("captured calls:", {k: v for k, v in calls.items() if k.startswith(("L2", "L8", "message"))})
    fx["text/input_ids"] = ids.numpy()
    fx["text/logits"] = to_np(out.logits)
    for k, v in caps.items():
        fx["cap/" + k] = v

    # fp64 noise floor: the same model in float64, layer outputs at every call + logits
    model.double()
    caps64: dict[str, np.ndarray] = {}
    calls.clear()
    hooks64 = []
    for L in CAPTURE:
        def lay64(p, a, kw, out):
            caps64[p] = out.detach().cpu().numpy()
        hooks64.append(lm.layers[L].register_forward_hook(mk(f"L{L}", lay64), with_kwargs=True))
    # The reference casts to fp32 in many places (`.float()`); for an fp64 floor those
    # casts are redirected to float64. (Explicit dtype=torch.float32 softmax/accumulators
    # stay fp32: ~1e-7 relative, far below the fp32 run's error.)
    _float = torch.Tensor.float
    torch.Tensor.float = lambda self, *a, **k: self.double() if self.is_floating_point() else _float(self, *a, **k)
    try:
        out64 = model(input_ids=ids, use_cache=False)
    finally:
        torch.Tensor.float = _float
    for h in hooks64:
        h.remove()
    model.float()
    fx["text/logits64"] = out64.logits.detach().numpy()
    for k, v in caps64.items():
        fx[f"cap64/{k}/out"] = v
    print(f"torch fp32 vs fp64 logits max {float((out64.logits.float() - out.logits).abs().max()):.2e}")

    # control: the message path is not a no-op (passes 2..3 change the logits)
    one = Inkling2LoopConfig(text_config={**TEXT, "loop_config": {**TEXT["loop_config"], "num_passes": 1}},
                             vision_config=VISION, image_token_id=IMAGE_TOKEN)
    model.config.text_config.loop_num_passes = 1
    out1 = model(input_ids=ids, use_cache=False)
    model.config.text_config.loop_num_passes = 3
    fx["text/logits_1pass"] = to_np(out1.logits)
    print(f"1-pass vs 3-pass logits max diff {float((out1.logits - out.logits).abs().max()):.3f} (must be large)")

    # causality sanity
    ids2 = ids.clone()
    ids2[:, 30:] = (ids2[:, 30:] + 3) % tc.unpadded_vocab_size
    leak = float((model(input_ids=ids2, use_cache=False).logits[:, :30] - out.logits[:, :30]).abs().max())
    assert leak < 1e-4, leak
    print(f"causality: {leak:.2e}")

    # the PR's own cache (appended per-pass loop layers): prefill 17 + decode, diagnostic only
    o = model(input_ids=ids[:, :17], use_cache=True)
    cache = o.cache if getattr(o, "cache", None) is not None else o.past_key_values
    steps = [o.logits[:, -1]]
    for t in range(17, T):
        o = model(input_ids=ids[:, t:t + 1], cache=cache, use_cache=True)
        cache = o.cache if getattr(o, "cache", None) is not None else o.past_key_values
        steps.append(o.logits[:, -1])
    fx["text/ref_cached_decode_logits"] = to_np(torch.stack(steps, 1))
    print(f"PR DynamicCache ({len(cache.layers)} cache layers) prefill17+decode vs one-shot: "
          f"{float((torch.stack(steps, 1) - out.logits[:, 16:]).abs().max()):.2e}")

    # multimodal
    grid = torch.tensor([[1, 2, 3], [1, 1, 2]])
    side = VISION["patch_size"] * VISION["spatial_merge_size"]
    pix = torch.rand((int(grid.prod(-1).sum()), side, side, 3), generator=g) * 2 - 1
    mm_ids = torch.randint(2, tc.unpadded_vocab_size, (1, 21), generator=g)
    mm_ids[mm_ids == IMAGE_TOKEN] = 5
    mm_ids[0, 3:9] = IMAGE_TOKEN
    mm_ids[0, 14:16] = IMAGE_TOKEN
    mm = model(input_ids=mm_ids, pixel_values=pix, image_grid_thw=grid, use_cache=False)
    fx.update({"mm/pixel_values": to_np(pix), "mm/image_grid_thw": grid.numpy(),
               "mm/input_ids": mm_ids.numpy(), "mm/logits": to_np(mm.logits)})

    # ── the PR's dequant op, exhaustively ──
    class _P:
        def __init__(self, dt):
            self.dt = dt

        def get_parameter(self, name):
            return torch.empty(0, dtype=self.dt)

    op = Inkling2LoopDequantizeExperts()
    codes = torch.arange(256, dtype=torch.uint8).repeat(256, 1)[None]                   # [1, 256, 256] bytes
    sb = torch.arange(256, dtype=torch.uint8)[:, None].repeat(1, 32)[None]            # [1, 256, 32] e4m3 bytes
    amaxes = torch.tensor([0.10528512, 0.3310525, 0.643172, 2688.0, 1.7], dtype=torch.float32)
    src = ["w", "s", "a", "d"]
    for i, a in enumerate(amaxes):
        for dt in (torch.float32, torch.bfloat16):
            r = op.convert({"w": codes, "s": sb.view(torch.float8_e4m3fn), "a": a[None], "d": torch.tensor([2688.0])},
                           src, ["o"], model=_P(dt), full_layer_name="x")["o"]
            fx[f"op/nvfp4/a{i}/{str(dt).split('.')[-1]}"] = to_np(r)
    fx["op/nvfp4/amax"] = amaxes.numpy()
    mcodes = torch.arange(256, dtype=torch.uint8).repeat(256, 1)[None].view(torch.float8_e4m3fn)
    msb = torch.arange(256, dtype=torch.uint8)[:, None].repeat(1, 8)[None]
    for dt in (torch.float32, torch.bfloat16):
        r = op.convert({"w": mcodes, "s": msb}, src, ["o"], model=_P(dt), full_layer_name="x")["o"]
        fx[f"op/mxfp8/{str(dt).split('.')[-1]}"] = to_np(r)

    meta = {"text_config": TEXT, "vision_config": VISION, "image_token_id": IMAGE_TOKEN,
            "model_type": "inkling2_loop", "mtp_config": {"num_hidden_layers": 1},
            "mxfp8_layers": list(MXFP8_LAYERS), "drafter_keys": list(DRAFTER),
            "reference": "transformers PR #51050 @6173a2f679ff4ed393afc499aefc569da7e68bc1"}
    fx["config_json"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez_compressed(OUT, **fx)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB, {len(fx)} arrays)")


if __name__ == "__main__":
    main()
