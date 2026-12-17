"""Save and export. The exported graph reads a 256 x 256 thumbnail and gives the table and the weights."""
from __future__ import annotations

import torch

from .predictor import THUMB, AdaptiveLut, LutOnly


def load_model(path: str) -> AdaptiveLut:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = AdaptiveLut(count=state["count"], n=state["n"])
    model.load_state_dict(state["model"])
    return model.eval()


def export_onnx(model: AdaptiveLut, path: str) -> None:
    model = model.eval().cpu()
    dummy = torch.zeros(1, 3, THUMB, THUMB)
    torch.onnx.export(LutOnly(model), (dummy,), path, input_names=["thumb"], output_names=["lut", "weights"],
                      dynamic_axes={"thumb": {0: "batch"}, "lut": {0: "batch"}, "weights": {0: "batch"}},
                      opset_version=17, dynamo=False)
