# PCB / Semiconductor Defect Classification: Validation Study

An honest evaluation of an 8-class defect classifier on 632 images from mixed sources. The main finding is about generalisation: a strong in-distribution score that does not transfer to a different source. The study also exports a model to ONNX and runs it in a local Streamlit dashboard.

## Headline results
- **Baseline (original training recipe), grouped 5-fold CV, 8 classes, ConvNeXt-Tiny: 70.7% accuracy, macro F1 0.672.** Early stopping used a validation split taken from each training fold, so the test fold was never used to choose a model.
- **Transfer to a new source does not work.** For the three classes both sources share (cracks, malformed vias, scratches), accuracy is near chance (33%) in both directions:
  - Carinthia → other sources: 28.2% (n = 85)
  - Other sources → Carinthia: 36.7% (n = 150)
- Equalising image sharpness did not remove the source effect.
- The holdout set (20%, 127 images) has **not** been evaluated.

**Deployed model (EfficientNet-B0, ONNX):** 75.1% accuracy and macro F1 0.720 on grouped 5-fold CV, using the benchmark recipe, so it is not directly comparable to the 70.7% baseline. Trained on the 505 trainval images only. The ONNX export matched PyTorch on 64 of 64 training images, with a largest probability difference of 0.000006. Batch-1 inference, measured on Colab hardware: ONNX Runtime CPU median 15.2 ms per image, versus 48.2 ms for PyTorch CPU and 10.1 ms for PyTorch on a T4 GPU. The model file is 16 MB.

Full tables and caveats: [docs/RESULTS.md](docs/RESULTS.md). Limits and intended use: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## What this shows
1. A strong in-distribution score can hide a source shortcut. The original data contained a source signal (image scale and look) that the model can use.
2. Grouped validation by duplicate cluster is not enough when sources differ. Cross-source testing is needed to measure generalisation.
3. The most useful next step is leave-one-archive-out testing across all eight classes, which is not yet done.

## Data
632 images, 8 classes, from 17 source files: 5 Carinthia `.npz` files (52×52 px) and 12 zip archives (native sizes 21 px to 2048 px). Raw folder names `opens` and `shorts` are normalised to `open` and `short`. Provenance for every image is recorded in `dataset_prepared/raw_manifest.csv`.

## Method
- Duplicate audit (correlation ≥ 0.98, including flips and rotations) to build groups.
- Grouped, class-stratified 20% holdout plus 5 grouped folds (`tools/make_splits.py`).
- Baseline training: ConvNeXt-Tiny, backbone frozen for 10 epochs then unfrozen at learning rate 1e-5, AdamW, label smoothing 0.1, early stopping on validation loss (patience 8), seed 42. Colab T4 GPU.
- Deployed model: EfficientNet-B0, 25 epochs on trainval only, exported with `tools/export_onnx_bench.py` (opset 17, dynamic batch).
- Metrics: accuracy with Wilson 95% intervals, macro F1, per-class precision and recall, expected calibration error.

## Dashboard (Streamlit + ONNX Runtime)
The dashboard uploads a PCB image, predicts the defect class with the ONNX model, and marks the result as auto-accept or send-to-review based on a confidence threshold. Each inspection is logged to a local SQLite history, and reviewers can correct labels. Inference runs on CPU and needs no PyTorch.

Setup (Windows, PowerShell):
```
pip install -r requirements_dashboard.txt
mkdir models
copy <path to model.onnx> models\efficientnet_b0_pcb.onnx
streamlit run pcb_dashboard.py
```
The model file is not in git (`*.onnx` is ignored). Produce it with `tools/export_onnx_bench.py`, or copy it from the export folder.

The default threshold of 0.80 is a placeholder. It has not been calibrated for the EfficientNet model.

## Limitations
- Small test sets. Several per-class and cross-source counts are 15–20 images, so single-image changes shift results by several points.
- The cross-source tests use only the three shared classes.
- The model is overconfident on images from other sources.
- The deployed model's 75.1% comes from grouped CV on the benchmark recipe, and its cross-source transfer has not been tested.
- Latency was measured on Colab hardware, not on the target device.
- Not yet done: unknown-input rejection, Grad-CAM, the holdout evaluation, and threshold calibration for the deployed model.

## Reproduce
```
python tools/prepare_raw.py --raw dataset_raw --out dataset_prepared
python tools/make_splits.py --root dataset_prepared --out data/splits
python tools/bench.py --data dataset_prepared --manifest data/splits/manifest.csv --recipe original --models convnext_tiny --views orig --epochs 60 --tag baseline_original
python tools/export_onnx_bench.py --data dataset_prepared --manifest data/splits/manifest.csv --model efficientnet_b0 --out results/export_effnet
```
Training ran on Google Colab (NVIDIA T4, plus CPU for the export check). The local PC could not load PyTorch because of a Windows Application Control policy.

## Future work
- Leave-one-archive-out evaluation across all eight classes.
- Source-balanced training and a reverse-direction check on all classes.
- Holdout evaluation, once the model is frozen.
- Threshold calibration for the deployed model, using out-of-fold predictions.
- An API for the model, and a hosted dashboard.
