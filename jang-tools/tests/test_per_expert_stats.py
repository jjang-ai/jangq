"""One Hessian file per expert: every expert must be packed with its own statistics."""

import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jang_tools.pipeline.janght_builder import _load_stats_for_tensor, convert_model_janght

K, EXPERTS = 128, 3
MOE = "model.layers.0.mlp.experts"


def _hessian(seed):
    x = np.random.default_rng(seed).standard_normal((4 * K, K)).astype(np.float32)
    x *= np.exp(np.random.default_rng(100 + seed).uniform(-2, 2, K)).astype(np.float32)
    return x.T @ x


def _load(folder):
    keys = [f"{MOE}.{e}.down_proj.weight" for e in range(EXPERTS)]
    return _load_stats_for_tensor(folder, f"{MOE}.down_proj.weight", keys[0], 0, EXPERTS, K, role="routed_dn",
                                  expert_keys=keys)


def test_each_expert_gets_its_own_file(tmp_path):
    for e in (0, 2):  # expert 1 saw no tokens
        save_file({"H": _hessian(e)}, str(tmp_path / f"{MOE}.{e}.down_proj.safetensors"))
    stats = _load(tmp_path)
    assert stats[1] is None
    for e in (0, 2):
        np.testing.assert_array_equal(stats[e].H_q.numpy(), _hessian(e))


def test_file_for_the_whole_projection_still_wins(tmp_path):
    save_file({"H": _hessian(0)}, str(tmp_path / f"{MOE}.0.down_proj.safetensors"))
    save_file({"H": np.stack([_hessian(e) for e in range(EXPERTS)])}, str(tmp_path / f"{MOE}.down_proj.safetensors"))
    np.testing.assert_array_equal(_load(tmp_path)[1].H_q.numpy(), _hessian(1))


def test_stacked_file_named_after_the_first_expert(tmp_path):
    save_file({"H": np.stack([_hessian(e) for e in range(EXPERTS)])}, str(tmp_path / f"{MOE}.0.down_proj.safetensors"))
    stats = _load(tmp_path)
    for e in range(EXPERTS):
        np.testing.assert_array_equal(stats[e].H_q.numpy(), _hessian(e))


def _source(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": K, "num_hidden_layers": 1}))
    rng = np.random.default_rng(0)
    w = {f"{MOE}.{e}.down_proj.weight": rng.standard_normal((64, K)).astype(np.float32) for e in range(EXPERTS)}
    save_file(w, str(src / "model.safetensors"))
    return src, w


def test_only_a_later_expert_is_calibrated(tmp_path):
    src, w = _source(tmp_path)
    plan = {"tensor_specs": dict.fromkeys(w, {"mode": "jangt", "kbits": 2.0})}
    stats = tmp_path / "stats"
    stats.mkdir()
    file = stats / f"{MOE}.2.down_proj.safetensors"
    save_file({"H": _hessian(2)}, str(file))
    convert_model_janght(src, tmp_path / "out", plan, device="cpu", hessian_dir=stats)

    save_file({"H": _hessian(2)[:64, :64]}, str(file))
    with pytest.raises(ValueError, match="does not fit"):
        convert_model_janght(src, tmp_path / "out2", plan, device="cpu", hessian_dir=stats)


@pytest.mark.parametrize("spec", [{"mode": "jangt", "kbits": 2.0}, {"mode": "jangtq2", "bits": 2}], ids=["jangt", "jangh"])
def test_per_expert_and_stacked_files_give_the_same_bundle(tmp_path, spec):
    src, w = _source(tmp_path)
    per_expert, stacked = tmp_path / "per_expert", tmp_path / "stacked"
    per_expert.mkdir(), stacked.mkdir()
    for e in range(EXPERTS):
        save_file({"H": _hessian(e)}, str(per_expert / f"{MOE}.{e}.down_proj.safetensors"))
    save_file({"H": np.stack([_hessian(e) for e in range(EXPERTS)])}, str(stacked / f"{MOE}.down_proj.safetensors"))

    bundles = []
    for folder in (per_expert, stacked):
        out = tmp_path / f"out_{folder.name}"
        convert_model_janght(src, out, {"tensor_specs": dict.fromkeys(w, spec)}, device="cpu", hessian_dir=folder)
        bundles.append({k: v for f in out.glob("model-*.safetensors") for k, v in load_file(str(f)).items()})
    assert bundles[0].keys() == bundles[1].keys()
    for name, value in bundles[1].items():
        np.testing.assert_array_equal(bundles[0][name], value, err_msg=name)
