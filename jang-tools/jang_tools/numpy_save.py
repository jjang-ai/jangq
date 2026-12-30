"""Save NumPy arrays that aren't contiguous, such as slices and transposes."""

import numpy as np
from safetensors.numpy import save_file as _save_file


def save_file(tensors, filename, metadata=None):
    """Like safetensors.numpy.save_file, which from 0.8 on reads such arrays wrongly."""
    tensors = {
        name: value if value.flags.c_contiguous else np.ascontiguousarray(value)
        for name, value in tensors.items()
    }
    _save_file(tensors, filename, metadata=metadata)
