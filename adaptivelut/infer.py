"""Run the exported predictor with ONNX Runtime on a processor."""
from __future__ import annotations

import numpy as np

from .predictor import thumbnail


class OnnxPredictor:
    def __init__(self, path: str, threads: int = 0):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])

    def predict(self, img: np.ndarray):
        """img uint8 (H, W, 3). Returns the table (N, N, N, 3) and the weights."""
        lut, w = self.session.run(None, {"thumb": thumbnail(img)[None]})
        return lut[0], w[0]
