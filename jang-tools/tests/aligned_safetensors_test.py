import json
import struct

from jang_tools.format.aligned_safetensors import (
    DEFAULT_PAGE_ALIGN,
    rewrite_aligned_safetensors,
    verify_safetensors_alignment,
    verify_safetensors_page_alignment,
)


def _write_deliberately_unaligned(path):
    tensors = {
        "half": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]},
        "word": {"dtype": "U32", "shape": [1], "data_offsets": [2, 6]},
        "__metadata__": {"format": "mlx"},
    }
    encoded = json.dumps(tensors, separators=(",", ":")).encode()
    # Force data_start to 0 mod 4. The preceding two-byte F16 payload then
    # places the U32 tensor at an invalid absolute offset congruent to 2.
    encoded += b" " * ((-(8 + len(encoded))) % 4)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        handle.write(b"abWXYZ")


def test_streaming_rewrite_preserves_payloads_and_aligns_all_dtypes(tmp_path):
    source = tmp_path / "source.safetensors"
    output = tmp_path / "output.safetensors"
    _write_deliberately_unaligned(source)

    assert verify_safetensors_alignment(source) == (2, 1)
    rewrite_aligned_safetensors(source, output, chunk_bytes=2, page_align=0)
    assert verify_safetensors_alignment(output) == (2, 0)

    with output.open("rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
        payload = handle.read()
    assert header["__metadata__"] == {"format": "mlx"}
    assert payload[0:4] == b"WXYZ"
    assert payload[4:6] == b"ab"


def test_16k_page_alignment_places_page_multiple_tensors_first(tmp_path):
    source = tmp_path / "mixed.safetensors"
    output = tmp_path / "mixed_16k.safetensors"
    # Tiny non-page tensor placed before a 16 KiB tensor in the source file
    tiny = b"ab"
    big = bytes([i % 251 for i in range(DEFAULT_PAGE_ALIGN)])
    tensors = {
        "tiny_f16": {"dtype": "F16", "shape": [1], "data_offsets": [0, len(tiny)]},
        "big_u32": {
            "dtype": "U32",
            "shape": [DEFAULT_PAGE_ALIGN // 4],
            "data_offsets": [len(tiny), len(tiny) + len(big)],
        },
    }
    encoded = json.dumps(tensors, separators=(",", ":")).encode()
    with source.open("wb") as h:
        h.write(struct.pack("<Q", len(encoded)))
        h.write(encoded)
        h.write(tiny)
        h.write(big)

    rewrite_aligned_safetensors(source, output, page_align=DEFAULT_PAGE_ALIGN)
    assert verify_safetensors_alignment(output) == (2, 0)
    total_b, pg_b, pct = verify_safetensors_page_alignment(output, page_align=DEFAULT_PAGE_ALIGN)
    assert total_b == len(tiny) + len(big)
    # Both big_u32 (offset 0) and tiny_f16 (offset 16384) land on 16 KiB boundaries!
    assert pg_b == total_b
    assert pct == 100.0
    with output.open("rb") as h:
        hlen = struct.unpack("<Q", h.read(8))[0]
        assert (8 + hlen) % DEFAULT_PAGE_ALIGN == 0
        hdr = json.loads(h.read(hlen))
        assert hdr["big_u32"]["data_offsets"] == [0, DEFAULT_PAGE_ALIGN]
        assert h.read(DEFAULT_PAGE_ALIGN) == big
        assert h.read(2) == tiny
