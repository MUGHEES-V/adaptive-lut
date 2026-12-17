"""The 256 x 256 copy of the photo that the predictor reads. Kept apart from the network so that the command line needs
only NumPy, Pillow and ONNX Runtime, not PyTorch."""
from __future__ import annotations

import numpy as np

THUMB = 256


def thumbnail(img: np.ndarray) -> np.ndarray:
    """8-bit (H, W, 3) to the 256 x 256 float array (3, 256, 256) the predictor reads. The picture is
    squashed to a square, as the aspect does not matter to a colour table."""
    from PIL import Image

    small = Image.fromarray(img).resize((THUMB, THUMB), Image.BILINEAR)
    return (np.asarray(small, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy()
