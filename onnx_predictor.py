"""
ONNX-only predictor for the PCB VisionGuard dashboard.

Runs the exported EfficientNet-B0 with ONNX Runtime (CPU). No PyTorch needed.
Preprocessing matches training exactly (tools/bench_utils.py read_view 'orig' + ImageNet normalisation).
"""

from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "efficientnet_b0_pcb.onnx"

# Sorted folder names, same order the model was trained with (matches config.CLASS_NAMES).
CLASSES = ["bridges", "clean", "cracks", "malformed_vias", "open", "other", "scratches", "short"]
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _resize(im, w, h):
    down = (w / im.shape[1]) < 1 and (h / im.shape[0]) < 1
    return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA if down else cv2.INTER_CUBIC)


def preprocess(image_bytes: bytes) -> np.ndarray:
    """Uploaded file bytes -> float32 array of shape (1, 3, 224, 224)."""
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("This file could not be read as an image.")
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = _resize(im, SIZE, SIZE)
    x = (im.astype(np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


class OnnxPredictor:
    def __init__(self, model_path: Path = MODEL_PATH):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Copy model.onnx from results/export_effnet/ "
                f"into the models/ folder and rename it efficientnet_b0_pcb.onnx."
            )
        self.model_path = model_path
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, image_bytes: bytes) -> dict:
        x = preprocess(image_bytes)
        t0 = time.perf_counter()
        logits = self.session.run(None, {self.input_name: x})[0][0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        p = np.exp(logits - logits.max())
        p = p / p.sum()
        order = np.argsort(p)[::-1]
        return {
            "label": CLASSES[int(order[0])],
            "confidence": float(p[order[0]]),
            "top3": [(CLASSES[int(i)], float(p[i])) for i in order[:3]],
            "probs": {c: float(v) for c, v in zip(CLASSES, p)},
            "latency_ms": round(latency_ms, 1),
        }


def decide(confidence: float, threshold: float) -> str:
    """'auto' if the model is confident enough, otherwise 'review' (a person checks it)."""
    return "auto" if confidence >= threshold else "review"
