"""Quantize FLUX 3 Image Klein through mflux's Flux3KleinEdit save path (one bundle = text-to-image AND reference
editing; same model, the edit class just adds reference-image conditioning).
Usage: python save_flux3.py <bits 4|6|8> <source dir> <output dir>
"""
import sys, time
from mflux.models.flux3.variants import Flux3KleinEdit

bits, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
t = time.time()
model = Flux3KleinEdit(quantize=bits, model_path=src)
print("loaded+quantized", round(time.time() - t, 1), "s bits=", getattr(model, "bits", bits), flush=True)
model.save_model(out)
print("SAVED", out, round(time.time() - t, 1), "s", flush=True)
