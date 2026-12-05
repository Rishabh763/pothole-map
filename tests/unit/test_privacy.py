import numpy as np
import pytest
from pothole.privacy.blur import Anonymizer, MockBoxDetector, blur_regions, build_anonymizer


def noisy(h=200, w=300):
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


def test_blur_only_inside_padded_box():
    img = noisy()
    out = blur_regions(img, [(100, 50, 150, 100, 0.9)], kernel_frac=0.5, pad_frac=0.0)
    assert np.array_equal(out[:50], img[:50]) and np.array_equal(out[:, :100], img[:, :100])
    assert out[50:100, 100:150].std() < img[50:100, 100:150].std() * 0.5


def test_anonymizer_unions_detectors():
    img = noisy()
    a = Anonymizer([MockBoxDetector([(0, 0, 40, 40, 1.0)]), MockBoxDetector([(200, 100, 260, 160, 1.0)])])
    out, n = a(img)
    assert n == 2
    assert not np.array_equal(out[0:40, 0:40], img[0:40, 0:40])
    assert not np.array_equal(out[100:160, 200:260], img[100:160, 200:260])


def test_fail_closed_when_model_missing(settings):
    s = settings.model_copy(deep=True)
    s.privacy.face_detector = "yunet"
    s.privacy.yunet_model = "/nonexistent/yunet.onnx"
    with pytest.raises(FileNotFoundError):
        build_anonymizer(s)
    s.privacy.fail_closed = False
    assert build_anonymizer(s).detectors[0].name == "none"
