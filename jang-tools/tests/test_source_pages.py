"""A zero page can have a valid safetensors header, shape and file size."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jang_tools.pipeline.janght_builder import convert_model_janght, plan_model_janght


class SourcePages(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "src"
        self.dst = self.src.parent / "out"
        self.src.mkdir()
        self.main = self.src / "model.safetensors"
        self.draft = self.src / "dspark" / "draft_model.safetensors"
        self.draft.parent.mkdir()
        (self.src / "config.json").write_text(json.dumps(
            dict(model_type="bailing_moe_v3", hidden_size=128, num_hidden_layers=1)))
        self.norm = "dspark.layers.0.post_attention_layernorm.weight"
        self.proj = "model.layers.0.mlp.gate_proj.weight"
        rng = torch.Generator().manual_seed(4)
        save_file({self.proj: torch.randn(128, 128, dtype=torch.bfloat16, generator=rng),
                   "model.layers.0.input_layernorm.weight": torch.ones(128)}, self.main)
        save_file({self.norm: torch.ones(4096, dtype=torch.bfloat16),
                   "dspark.layers.0.attention.q_a_proj.weight": torch.zeros(128, 128),
                   "dspark.layers.0.mlp.gate.expert_bias": torch.zeros(128)}, self.draft)

    def run_pack(self, **options):
        plan = plan_model_janght(self.src, mode="janght", target_bpw=4.5)
        return convert_model_janght(self.src, self.dst, plan, device="cpu", **options)

    def test_ordinary_pack_preserves_zeros(self):
        self.assertGreater(self.run_pack()["num_quantized_modules"], 0)
        actual = load_file(self.dst / "dspark" / self.draft.name)
        for name, value in load_file(self.draft).items():
            self.assertTrue(torch.equal(value, actual[name]), name)
        self.assertTrue((self.dst / "model.safetensors.index.json").is_file())

    def test_ordinary_zero_centered_norm(self):
        (self.src / "config.json").write_text(json.dumps(
            dict(model_type="qwen3_5", hidden_size=128, num_hidden_layers=1)))
        weights = load_file(self.main)
        weights["model.layers.0.input_layernorm.weight"].zero_()
        save_file(weights, self.main)
        self.run_pack()

    def test_missing_shard(self):
        (self.src / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {self.proj: "missing.safetensors"}}))
        with self.assertRaises(FileNotFoundError):
            self.run_pack()

    def test_missing_draft_shard(self):
        index = self.draft.parent / "model.safetensors.index.json"
        other = "dspark.layers.0.mlp.gate.weight"
        index.write_text(json.dumps({"weight_map": {self.norm: self.draft.name, other: "extra.safetensors"}}))
        with self.assertRaisesRegex(ValueError, other):
            self.run_pack()
        self.assertFalse((self.dst / "model.safetensors.index.json").exists())
        save_file({other: torch.ones(128, 128)}, self.draft.parent / "extra.safetensors")
        self.run_pack()

    def test_truncated_draft(self):
        with self.draft.open("rb+") as f:
            f.truncate(self.draft.stat().st_size - 2)
        with self.assertRaises((SafetensorError, ValueError)):
            self.run_pack()
        self.assertFalse((self.dst / "model.safetensors.index.json").exists())

    def test_truncated_shard(self):
        with self.main.open("rb+") as f:
            f.truncate(self.main.stat().st_size - 2)
        with self.assertRaisesRegex(SafetensorError, "incomplete|offset|size|[Hh]eader"):
            self.run_pack()

    def test_zero_page_in_weight(self):
        with self.main.open("rb+") as f:
            f.seek(8192)
            f.write(bytes(4096))
        with self.assertRaisesRegex(ValueError, self.proj):
            self.run_pack()

    def test_unused_words(self):
        # Whole rows of zeros in a word table are fine. A hole in the same table is not.
        weights = load_file(self.main)
        table = torch.ones(64, 4096, dtype=torch.bfloat16)
        table[0] = 0
        table[50:] = 0
        name = "model.embed_tokens.weight"
        save_file(dict(weights, **{name: table}), self.main)
        self.run_pack()
        self.dst = self.dst.with_name("out2")
        table[20:22].view(-1)[3000:5048] = 0
        save_file(dict(weights, **{name: table}), self.main)
        with self.assertRaisesRegex(ValueError, name):
            self.run_pack()

    def test_stacked_experts(self):
        from jang_tools.pipeline.janght_builder import _check_zero_run
        # A dead output is a whole row of zeros inside one expert. A hole begins or ends inside a row.
        experts = torch.ones(8, 64, 4096, dtype=torch.bfloat16)
        experts[2, 5] = 0
        experts[4] = 0
        # Qwen4 sources have no ".weight" on these names.
        names = [f"mlp.experts.{p}{w}" for p in ("gate_up_proj", "down_proj") for w in ("", ".weight")]
        for name in names:
            _check_zero_run(name, experts)
        experts[6, 9:11].view(-1)[1000:3048] = 0
        for name in names:
            with self.subTest(name), self.assertRaisesRegex(ValueError, name):
                _check_zero_run(name, experts)
        kernels = torch.ones(512, 512, 3, dtype=torch.float32)  # conv1d
        kernels[7] = 0
        _check_zero_run("conv1d.weight", kernels)
        kernels[9].view(-1)[100:1200] = 0
        with self.assertRaisesRegex(ValueError, "conv1d"):
            _check_zero_run("conv1d.weight", kernels)

    def test_hole_from_the_start_of_a_row(self):
        from jang_tools.pipeline.janght_builder import _check_zero_run
        name = "mlp.experts.down_proj"
        for width in (1536, 3584):
            for size in (4096, 8192, 32768):  # numbers, two bytes each
                if size % width < 128:
                    continue
                w = torch.ones(2, 64, width, dtype=torch.bfloat16)
                w.view(-1)[5 * width:5 * width + size] = 0
                with self.subTest(width=width, size=size), self.assertRaisesRegex(ValueError, name):
                    _check_zero_run(name, w)
        # Unused rows stay accepted when the rows next to them end or begin with a zero, and a hole after them is still found.
        w = torch.ones(2, 64, 2048, dtype=torch.bfloat16)
        w[0, 9:20] = 0
        w[0, 8, -1] = w[0, 20, 0] = 0
        _check_zero_run(name, w)
        w[1].view(-1)[700:2800] = 0
        with self.assertRaisesRegex(ValueError, name):
            _check_zero_run(name, w)

    def test_zero_ling_draft_norm(self):
        save_file({self.norm: torch.zeros(4096, dtype=torch.bfloat16)}, self.draft)
        with self.assertRaisesRegex(ValueError, self.norm):
            self.run_pack()
        self.run_pack(dspark_mode="strip")

    def test_draft_expert(self):
        key = "dspark.layers.0.mlp.experts.0.down_proj.weight"
        weights = load_file(self.draft)
        weights[key] = torch.ones(128, 128, dtype=torch.bfloat16)
        weights[key].view(-1)[133:2181] = 0
        save_file(weights, self.draft)
        with self.assertRaisesRegex(ValueError, key):
            self.run_pack()

    def test_draft_norm(self):
        weights = load_file(self.draft)
        weights[self.norm][:3802] = 0
        save_file(weights, self.draft)
        with self.assertRaisesRegex(ValueError, self.norm):
            self.run_pack()
        self.assertFalse((self.dst / "model.safetensors.index.json").exists())


if __name__ == "__main__":
    unittest.main()
