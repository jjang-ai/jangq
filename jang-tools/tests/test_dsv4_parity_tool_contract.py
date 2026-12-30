import pytest

from jang_tools.dsv4.verify_bf16_identical import _compress_ratio_for_layer, run
from jang_tools.dsv4.verify_mlx_vs_torch import _window_size_for_mask


def test_dsv4_parity_probe_detects_compressed_layers_from_config():
    cfg = {
        "num_hidden_layers": 43,
        "compress_ratios": [0, 0, 4, 128, 4],
    }

    assert _compress_ratio_for_layer(cfg, 0) == 0
    assert _compress_ratio_for_layer(cfg, 1) == 0
    assert _compress_ratio_for_layer(cfg, 2) == 4
    assert _compress_ratio_for_layer(cfg, 3) == 128


def test_dsv4_parity_probe_refuses_compressed_layers_before_indexing(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"num_hidden_layers": 43, "compress_ratios": [0, 0, 4]}'
    )

    with pytest.raises(SystemExit) as exc:
        run(tmp_path, 2)

    assert "compress_ratio=4" in str(exc.value)
    assert "CSA/HSA compressor/indexer sparse attention" in str(exc.value)


def test_dsv4_mlx_vs_torch_mask_window_comes_from_mlx_layer_args():
    class Args:
        sliding_window = 128

    class Layer:
        args = Args()

    assert _window_size_for_mask(Layer(), fallback=256) == 128


def test_dsv4_mlx_vs_torch_mask_window_falls_back_to_torch_config():
    class Layer:
        pass

    assert _window_size_for_mask(Layer(), fallback=256) == 256


def test_uncompressed_probe_uses_plain_rotary_positions(tmp_path, monkeypatch):
    import json

    import mlx.core as mx
    import torch
    from safetensors.torch import save_file

    from jang_tools.dsv4 import verify_mlx_vs_torch
    from jang_tools.dsv4.layer_forward import Attention, Block, DSV4Config

    # V4-Flash has YaRN in the global config, but layer zero is uncompressed.
    config = dict(
        model_type="deepseek_v4", vocab_size=32, hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=512, qk_rope_head_dim=64,
        q_lora_rank=8, o_lora_rank=8, o_groups=2, num_hash_layers=1, n_routed_experts=2,
        n_shared_experts=1, num_experts_per_tok=1, moe_intermediate_size=16, compress_ratios=[0],
        rope_theta=10000, compress_rope_theta=160000, sliding_window=128,
        rope_scaling=dict(type="yarn", factor=16, original_max_position_embeddings=65536,
                          beta_fast=32, beta_slow=1),
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    block = Block(0, DSV4Config.from_config_json(config))
    with torch.no_grad():
        for param in block.parameters():
            param.normal_(0, 0.1)
        block.ffn.gate.tid2eid.zero_()
    weights = {"layers.0." + k: v.float() if v.is_floating_point() else v
               for k, v in block.state_dict().items()}
    weights.update({"head.weight": torch.zeros(32, 16), "embed.weight": torch.zeros(32, 16),
                    "norm.weight": torch.ones(16), "hc_head_fn": torch.zeros(4, 64),
                    "hc_head_scale": torch.ones(1), "hc_head_base": torch.zeros(4)})
    save_file(weights, tmp_path / "model-00001-of-00001.safetensors")

    seen = []
    forward = Attention.forward

    def capture(self, x, freqs_cis):
        seen.append(freqs_cis)
        return forward(self, x, freqs_cis)

    monkeypatch.setattr(Attention, "forward", capture)
    with mx.stream(mx.cpu):
        verify_mlx_vs_torch.run(tmp_path, tmp_path)

    (phase,) = seen
    inv = 1.0 / (10000.0 ** (torch.arange(32).float() / 32))
    expected = torch.outer(torch.arange(8).float(), inv)
    torch.testing.assert_close(phase, torch.complex(expected.cos(), expected.sin()))


def test_compressed_probe_keeps_yarn_on_the_compression_base():
    import torch

    from jang_tools.dsv4.layer_forward import DSV4Config
    from jang_tools.dsv4.ops import precompute_freqs_cis

    cfg = DSV4Config()
    expected = precompute_freqs_cis(64, 128, 65536, 160000.0, 16.0, 32, 1)
    for ratio in (4, 128):
        torch.testing.assert_close(cfg.rotary_frequencies(128, ratio), expected)
