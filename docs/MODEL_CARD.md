# Model card: ConvNeXt-Tiny defect classifier (research prototype)

## Intended use
Research and learning: comparing grouped validation with cross-source testing on small defect-image data. Not for production inspection.

## Model
- ConvNeXt-Tiny, ImageNet-pretrained, fine-tuned for 25 epochs (AdamW, lr 1e-4, cosine schedule, label smoothing 0.1, class-weighted loss, mixed precision). Input 224×224 RGB.
- Fixed seed 42. The last epoch is reported. No checkpoint was selected on evaluation data.

## Data
632 images, 8 classes, from 17 source files (see docs/RESULTS.md). Sources differ in resolution, sharpness and look. Carinthia `.npz` images are 52×52 px and dominate four classes.

## Deployed model (EfficientNet-B0, ONNX)
- EfficientNet-B0, trained for 25 epochs on the 505 trainval images only (AdamW, lr 1e-4, cosine schedule, label smoothing 0.1, class-weighted loss). Input 224×224 RGB, ImageNet normalisation.
- Exported to ONNX (opset 17). ONNX Runtime matched PyTorch on 64 of 64 training images.
- Grouped 5-fold CV, benchmark recipe: 75.1% accuracy, macro F1 0.720. This is not the same recipe as the 70.7% baseline.
- File size: 16 MB. Latency on Colab CPU: 15 ms (ONNX Runtime), 48 ms (PyTorch). Latency on Colab T4 GPU (PyTorch): 10 ms.

## Performance (measured)
- Baseline (original recipe), grouped 5-fold CV, 8 classes: 70.7% accuracy, macro F1 0.67, calibration error 0.09.
- Benchmark recipe (sensitivity check, not the baseline): 75.6% accuracy, macro F1 0.73.
- Within one source (4 classes): 98.5% accuracy.
- Transfer across sources (3 shared classes): 28–37% accuracy, near chance (33%).

## Known limitations
- Source shortcut: the model relies on source appearance more than defect shape. Equalising sharpness does not remove this.
- Small test sets: some per-class and cross-source counts are 15–20 images, so single-image changes move results by several points.
- Calibration: the model is overconfident on out-of-source images (calibration error about 0.3–0.5).
- The holdout set is unused. No headline number on new data exists.
- No unknown-input rejection and no explanation maps (Grad-CAM) yet.
- Latency was measured on Colab hardware only, not on the device where the model would run.
- The deployed model's cross-source transfer has not been tested. Its 75.1% comes from grouped CV only.
- The auto-accept threshold (0.80) is a placeholder. It has not been calibrated for this model.
- Label quality has not been audited.

## Ethical and use notes
Do not use for safety-critical or commercial inspection decisions without validation on new data from the target process.
