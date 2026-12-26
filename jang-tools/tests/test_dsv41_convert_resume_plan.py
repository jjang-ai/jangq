"""Resuming the DSV4.1 converter with another --plan must not keep layers built with the old one."""

import json

import pytest

mx = pytest.importorskip("mlx.core")

from jang_tools.dsv41 import convert_dsv41_jang as conv  # noqa: E402

N_LAYERS = 3


class _NoShards:
    missing: list = []
    meta: dict = {}

    def __init__(self, *args, **kwargs):
        pass

    def keys(self):
        return []


@pytest.fixture
def run(tmp_path, monkeypatch):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"text_config": {"num_hidden_layers": N_LAYERS, "n_routed_experts": 1}})
    )
    built = []

    def fake_layer(shards, layer, plan, pool, n_experts):
        built.append(layer)
        bits = {proj: plan[proj][layer] for proj in conv.PROJ.values()}
        return (
            {f"layers.{layer}.ffn.experts.{p}.weight": mx.full((2,), b) for p, b in bits.items()},
            {p: {"bits": b} for p, b in bits.items()},
        )

    monkeypatch.setattr(conv, "Shards", _NoShards)
    monkeypatch.setattr(conv, "convert_routed_layer", fake_layer)

    def _run(plan=None, only_layers=None):
        built.clear()
        path = None
        if plan is not None:
            path = tmp_path / "plan.json"
            path.write_text(json.dumps(plan))
        conv.convert(src, dst, path, only_layers)
        return list(built)

    _run.dst = dst
    return _run


def _check_bundle(dst):
    """Every shard on disk is in the index and holds the bits that config.json names."""
    weight_map = json.loads((dst / "model.safetensors.index.json").read_text())["weight_map"]
    quant = json.loads((dst / "config.json").read_text())["quantization"]
    assert {p.name for p in dst.glob("*.safetensors")} == set(weight_map.values())
    for name, file in weight_map.items():
        assert int(mx.load(str(dst / file))[name][0]) == quant[name[: -len(".weight")]]["bits"]


def test_same_plan_keeps_finished_layers(run):
    assert run(only_layers=[0, 1]) == [0, 1]
    assert run() == [2]
    assert run() == []
    _check_bundle(run.dst)


def test_other_plan_rebuilds_only_the_layers_it_changes(run):
    assert run(only_layers=[0, 1]) == [0, 1]
    assert run({"down_proj": {"1": 4}}) == [1, 2]
    _check_bundle(run.dst)


def test_other_plan_on_a_finished_bundle(run):
    run()
    assert run({"gate_proj": {"2": 4}}) == [2]
    _check_bundle(run.dst)


def test_kill_right_after_replacing_a_shard(run, monkeypatch):
    """The new shard is in place but the progress file was not saved: the layer must not pass for the old plan."""
    run(only_layers=[0, 1])
    path_replace = conv.Path.replace

    def replace_then_die(self, target):
        path_replace(self, target)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(conv.Path, "replace", replace_then_die)
        with pytest.raises(KeyboardInterrupt):
            run({"down_proj": {"1": 4}}, only_layers=[1])
    assert run() == [1, 2]
    _check_bundle(run.dst)


@pytest.mark.parametrize("partial", [True, False])
def test_changed_plan_can_replace_existing_shards_on_windows(run, monkeypatch, partial):
    run(only_layers=[0, 1] if partial else None)
    rename = conv.Path.rename

    def windows_rename(self, target):
        if conv.Path(target).exists():
            raise FileExistsError(target)
        return rename(self, target)

    monkeypatch.setattr(conv.Path, "rename", windows_rename)
    run({"down_proj": {"1": 4}})
    _check_bundle(run.dst)
