"""One partial audio hop is still a valid frame after center padding."""

import numpy as np

from jang_tools.nemotron_omni.audio_features import extract_mel_features, extract_mel_features_batch


def test_single_frame_normalization_in_mixed_batch():
    fragment = np.linspace(-0.5, 0.5, 80, dtype=np.float32)
    clip = np.linspace(-0.5, 0.5, 320, dtype=np.float32)
    features, mask = extract_mel_features_batch([fragment, clip])
    np.testing.assert_array_equal(mask, [[1, 0, 0], [1, 1, 1]])
    assert np.isfinite(features).all()
    np.testing.assert_array_equal(features[0, 0], np.zeros(128))
    np.testing.assert_array_equal(features[1], extract_mel_features(clip)[0])
    assert extract_mel_features(fragment, normalize=False).any()
