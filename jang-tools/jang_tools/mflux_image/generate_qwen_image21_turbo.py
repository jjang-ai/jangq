"""mflux reference generation/edit for Qwen-Image-2.1-Turbo (8 steps, qwen21_turbo scheduler, guidance 1).

Usage: python gen_q21_turbo.py <bundle or source dir> <out.png> <seed> "<prompt>" [width height] [--ref a.png ...] [--bits N]
"""
import sys, time
from mflux.models.common.config.config import Config  # noqa: F401  (import side effects register configs)
from mflux.models.qwen21.model.qwen21_scheduler import Qwen21TurboScheduler  # noqa: F401  registers qwen21_turbo
from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit

args = sys.argv[1:]
refs, bits = [], None
if "--ref" in args:
    i = args.index("--ref"); refs = args[i + 1:]; args = args[:i]
if "--bits" in args:
    i = args.index("--bits"); bits = int(args[i + 1]); del args[i:i + 2]
path, out, seed, prompt = args[0], args[1], int(args[2]), args[3]
w = int(args[4]) if len(args) > 4 else 1024
h = int(args[5]) if len(args) > 5 else 1024
t = time.time()
model = QwenImage21Edit(quantize=bits, model_path=path)
print("loaded", round(time.time() - t, 1), "s", flush=True)
t = time.time()
image = model.generate_image(
    seed=seed, prompt=prompt, num_inference_steps=8, guidance=1.0, width=w, height=h,
    image_paths=refs or None, scheduler="qwen21_turbo")
image.save(out)
print("GENERATED", out, round(time.time() - t, 1), "s", flush=True)
