"""A bad interval must not be normalized into a different, valid weight file."""
import json

import numpy as np
import pytest
from safetensors.numpy import save_file, load_file

from jang_tools.format.aligned_safetensors import rewrite_aligned_safetensors
from jang_tools.format.v2_check import check_v2_bundle


def test_refuse_overlapping_ranges_before_align(tmp_path):
    path = tmp_path / "model.safetensors"
    for filename in ("config.json", "jang_config.json"):
        (tmp_path / filename).write_text("{}")
    data = {k: np.array([i], np.float32) for i, k in enumerate("abc")}
    save_file(data, path)
    rewrite_aligned_safetensors(path)
    for key, value in load_file(path).items():
        np.testing.assert_array_equal(value, data[key])
    assert not check_v2_bundle(tmp_path)[1]

    # The second descriptor points to the first payload. The file size is still right.
    raw = path.read_bytes()
    start = 8 + int.from_bytes(raw[:8], "little")
    hdr = json.loads(raw[8:start])
    hdr["b"]["data_offsets"] = hdr["a"]["data_offsets"]
    broken = raw[:8] + json.dumps(hdr).encode().ljust(start - 8) + raw[start:]
    assert len(broken) == len(raw)
    path.write_bytes(broken)
    _, errors = check_v2_bundle(tmp_path)
    with pytest.raises(ValueError, match="offset"):
        rewrite_aligned_safetensors(path)
    assert path.read_bytes() == broken
    assert len(errors) == 1 and "offset" in errors[0]
