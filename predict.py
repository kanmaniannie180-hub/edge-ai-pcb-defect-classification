"""
Command-line prediction with the ONNX model (no PyTorch needed).

Usage:
  python predict.py image.png
  python predict.py img1.png img2.jpg --threshold 0.9
"""

import argparse
from pathlib import Path

from onnx_predictor import OnnxPredictor, decide


def main():
    ap = argparse.ArgumentParser(description="Classify PCB images with the ONNX model.")
    ap.add_argument("images", nargs="+", help="one or more image files")
    ap.add_argument("--threshold", type=float, default=0.80,
                    help="confidence needed for auto-accept (default 0.80, a placeholder)")
    args = ap.parse_args()

    predictor = OnnxPredictor()
    for path in args.images:
        try:
            data = Path(path).read_bytes()
            result = predictor.predict(data)
        except (OSError, ValueError) as e:
            print(f"{path}: ERROR - {e}")
            continue
        decision = decide(result["confidence"], args.threshold)
        print(f"{path}: {result['label']} ({result['confidence']:.1%}) -> {decision.upper()}")


if __name__ == "__main__":
    main()