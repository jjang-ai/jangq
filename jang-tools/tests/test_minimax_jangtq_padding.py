from pathlib import Path


def test_minimax_jangtq_converter_pads_experts_to_router_alignment():
    src = (
        Path(__file__).resolve().parents[1]
        / "jang_tools"
        / "convert_minimax_jangtq.py"
    ).read_text()

    assert "EXPERT_PAD_MULTIPLE = 32" in src
    assert "n_experts_padded" in src
    assert "router decode speed alignment" in src
    assert "-10000.0" in src
    assert 'config["num_local_experts"] = n_experts_padded' in src


def test_minimax_jangtq_converter_adds_inert_dummy_tq_experts():
    src = (
        Path(__file__).resolve().parents[1]
        / "jang_tools"
        / "convert_minimax_jangtq.py"
    ).read_text()

    assert "Adding {expert_pad_count} inert padded experts" in src
    assert ".tq_packed" in src
    assert ".tq_norms" in src
    assert ".tq_bits" in src
    assert "np.zeros(shape, dtype=np.uint32)" in src
