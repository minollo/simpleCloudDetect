import numpy as np
import pytest
from PIL import Image

from native384.preprocess import prepare_frame


@pytest.mark.parametrize(("size", "box"), [
    ((2712, 1538), (515, 0, 2053, 1538)),
    ((420, 384), (0, 0, 384, 384)),
    ((384, 384), (0, 0, 384, 384)),
    ((384, 500), (0, 58, 384, 442)),
])
def test_native_crop(size, box):
    image = Image.fromarray(np.random.default_rng(4).integers(256, size=size[::-1], dtype=np.uint8))
    expected = image.convert("RGB").resize((384, 384), Image.Resampling.LANCZOS, box=box)
    np.testing.assert_array_equal(prepare_frame(image), expected)
