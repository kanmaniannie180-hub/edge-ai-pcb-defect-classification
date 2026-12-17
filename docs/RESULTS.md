# Results

## Summary
- **Baseline (original training recipe, grouped 5-fold CV, 8 classes, 505 images): accuracy 70.7%, macro F1 0.672, calibration error 0.090.** This is the fair baseline. Early stopping used a validation split taken from each training fold, so the test fold was never used to choose a model.
- A separate benchmark run (25 epochs, class-weighted loss, no early-stopping split) scored 75.6% accuracy and macro F1 0.729. It is not comparable to the baseline, because it used a different recipe and a different selection rule. Report it only as a sensitivity check, not as the headline.
- Within one source (Carinthia, 4 classes, 203 images, benchmark recipe): accuracy 98.5%, macro F1 0.982.
- Cross-source transfer for the three classes both sources share (cracks, malformed vias, scratches; benchmark recipe): near chance in both directions.
  - Carinthia to other sources: 28.2% accuracy (original), 30.6% (sharpness-equalised). n = 85.
  - Other sources to Carinthia: 36.7% (original), 30.0% (sharpness-equalised). n = 150.
  - Chance is 33%. The 95% ranges are roughly 18–38% and 29–44%, so neither direction is clearly above chance.
- The holdout set (20%, 127 images) has not been evaluated. No model choice was made on it.

## Main table (ConvNeXt-Tiny, grouped CV)
| Setting | Test images | Accuracy | Macro F1 | Calibration error (ECE) |
|---|---|---|---|---|
| **Baseline: original recipe** | 505 (8 classes) | 70.7% | 0.672 | 0.090 |
| Benchmark recipe, original images (sensitivity check) | 505 (8 classes) | 75.6% | 0.729 | 0.085 |
| Benchmark recipe, sharpness-equalised (sensitivity check) | 505 (8 classes) | 75.3% | 0.727 | 0.056 |

## Cross-source and within-source tests (benchmark recipe, not the baseline)
| Test | Setting | Accuracy | Macro F1 |
|---|---|---|---|
| Within Carinthia (benchmark recipe) | Original | 98.5% | 0.982 |
| Carinthia to other | Original | 28.2% | 0.282 |
| Carinthia to other | Sharpness-equalised | 30.6% | 0.332 |
| Other to Carinthia | Original | 36.7% | 0.296 |
| Other to Carinthia | Sharpness-equalised | 30.0% | 0.236 |

## What the evidence supports
- The pipeline trains and evaluates correctly, and the grouped splits contain no duplicate clusters across folds.
- The model separates classes well within one source and reaches about 75% macro F1 across 8 classes on grouped CV.
- The model does not transfer to images from a different source for the three shared classes.
- Equalising image sharpness does not remove the source effect.

## What it does not support
- Industrial or production accuracy.
- Performance on new PCB boards, cameras or lighting.
- Any claim from the holdout set.
- Edge deployment speed or memory (not measured yet).

## Data
- 632 images in 8 classes, from 17 source files: 5 Carinthia `.npz` files (52×52 px) and 12 zip archives (native sizes 21 px to 2048 px). See `dataset_prepared/raw_manifest.csv`.
- Class counts: clean 100, other 100, cracks 90, scratches 80, bridges 76, malformed vias 65, open 61, short 60.
- Source citations: [CITE: dataset sources and licences, to be added].

## Reproduce
```
python tools/prepare_raw.py --raw dataset_raw --out dataset_prepared
python tools/make_splits.py --root dataset_prepared --out data/splits
python tools/bench.py --data dataset_prepared --manifest data/splits/manifest.csv --models convnext_tiny --views orig,harm --tag cv_convnext
python tools/bench.py --data dataset_prepared --manifest data/splits/manifest.csv --mode xsource --train-family carinthia --test-family other --classes cracks,malformed_vias,scratches --models convnext_tiny --views orig,harm --tag xs_c2o
python tools/bench.py --data dataset_prepared --manifest data/splits/manifest.csv --mode xsource --train-family other --test-family carinthia --classes cracks,malformed_vias,scratches --models convnext_tiny --views orig,harm --tag xs_o2c
python tools/bench.py --data dataset_prepared --manifest data/splits/manifest.csv --mode cv --family carinthia --classes clean,cracks,malformed_vias,scratches --models convnext_tiny --views orig,harm --tag within_carinthia
```
Hardware: Google Colab, NVIDIA T4 GPU.

## Baseline per-group results (original recipe)
- Carinthia images: 95.6% accuracy. Other sources: 53.5% accuracy. The model is much weaker on images from the non-Carinthia sources.
- Training stopped early (epoch 44 on fold 4). Validation accuracy plateaued around 60–64% after unfreezing.

## Model screening (P3): same protocol for all models
Benchmark recipe (25 epochs, class-weighted loss), grouped 5-fold CV, 505 images, 8 classes, original images, one seed.

| Model | Accuracy | Macro F1 | Calibration error (ECE) | Parameters | Training time |
|---|---|---|---|---|---|
| ConvNeXt-Tiny (fine-tuned) | 75.6% | 0.729 | 0.085 | 27.8M | 6.8 min |
| EfficientNet-B0 (fine-tuned) | 75.1% | 0.720 | 0.099 | 4.0M | 4.9 min |
| ResNet50 (fine-tuned) | 73.9% | 0.707 | 0.081 | 23.5M | 5.7 min |
| MobileNetV3-Large (fine-tuned) | 72.5% | 0.705 | 0.087 | 4.2M | 4.0 min |
| DINOv2 ViT-S/14 (frozen, linear probe) | 68.3% | 0.653 | 0.083 | 22.1M (head trains only) | 3.0 min |

Reading the table:
- The four fine-tuned models are within about 3 points of each other. With 505 test images the 95% range is about ±4 points, so their ranking is not reliable.
- EfficientNet-B0 matches ConvNeXt-Tiny with about one-seventh of the parameters. This matters for edge deployment.
- The DINOv2 probe is a reference point, not a competitor. Frozen features alone give about 7 points less accuracy than fine-tuning.

## Ablations (P4): one change at a time
Base: benchmark recipe, ConvNeXt-Tiny, grouped 5-fold CV, 505 images, original images.

| Change | Accuracy | Macro F1 | Calibration error (ECE) |
|---|---|---|---|
| Base (class-weighted loss) | 75.6% | 0.729 | 0.085 |
| Remove class weights | 75.8% | 0.727 | 0.066 |
| Equalise sharpness (harm view) | 75.3% | 0.727 | 0.056 |

- Class weighting does not change accuracy or macro F1 on this data. The calibration difference is small and noisy.
- Equalising sharpness does not change accuracy either, but it links to the source-shortcut finding: the model does not rely mainly on sharpness.
- Not run: augmentation changes, resolution beyond 224, and external pretraining. These would need new runs and are listed as future work.

## Trust checks (P5): from the saved out-of-fold predictions
Base: benchmark recipe, ConvNeXt-Tiny, 505 images.

- Calibration: raw error 0.085; with temperature scaling, cross-fitted across folds, 0.084. Temperature scaling does not meaningfully fix calibration here. On the other sources it makes calibration worse (0.097 to 0.119).
- Selective prediction: keeping the 70% most confident predictions gives 90.7% accuracy. Keeping 50% gives 96.4%.
- Error detection: max-softmax confidence separates correct from wrong predictions with AUROC 0.87.
- Not done: unknown-input rejection (needs a run with one class held out) and Grad-CAM (needs saved weights).

## Raw result files: what was kept

The Colab session was reset during the project, which removed some raw output folders. The numbers above are the ones recorded from the Colab output at the time of each run. These raw files were lost: `baseline_original`, `xs_o2c`, `screen_others`, `screen_dino`, and `ablation_no_weights`. The files that were kept are `cv_convnext`, `within_carinthia`, `xs_c2o`, and `export_effnet`. Rerunning the lost runs is listed as optional future work.
