"""Quantize Qwen-Image-2.1-Turbo through mflux's QwenImage21Edit save path (keeps the Qwen3-VL vision tower,
so one bundle serves text-to-image AND reference editing; same layout the Swift loader reads for 2.1).

Usage: python save_q21_turbo.py <bits 4|6|8> <source dir> <output dir>
model_index.json (with the Turbo `sample_sigmas` grid) and scheduler/scheduler_config.json are copied by save_model.
"""
import json, sys, time
from pathlib import Path
from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit

bits, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
t = time.time()
model = QwenImage21Edit(quantize=bits, model_path=src)
print("loaded+quantized", round(time.time() - t, 1), "s bits=", model.bits, flush=True)
model.save_model(out)
grid = json.loads((Path(out) / "model_index.json").read_text()).get("sample_sigmas")
assert grid and len(grid) == 8, f"sample_sigmas missing from saved model_index.json: {grid}"
print("SAVED", out, round(time.time() - t, 1), "s sample_sigmas=", grid, flush=True)
