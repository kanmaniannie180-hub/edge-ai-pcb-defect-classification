# Audit of edge-ai-pcb-defect-classification (P0)

## Data
- 632 images, all 224x224, 8 classes. Train 440 / val 93 / test 99.
- Exact duplicates: 0. Near-duplicates (correlation >= 0.95, with flips and rotations): none cross splits for defect classes.
- The `clean` class is 92 near-identical flat gray images (one cluster). It is trivially separable, so its 100% F1 carries no information.
- Two near-identical `scratches` images, both in train.
- Earlier hash screen (46 of 192 val/test flagged) was mostly the flat `clean` images, so it overstated leakage.

## Results as saved in the repo
- Test accuracy 74.75% (74/99), macro F1 0.711. Best val accuracy 74.19%. 95% CI for test accuracy is about 65-82%.
- Weak classes: open F1 0.30, short 0.50, scratches 0.64.

## Open issue: image source
Images look like scanning-electron-microscope (SEM) micrographs of line patterns, vias and surfaces, not camera images of PCBs. Confirm the dataset source before using the "PCB" label. See class_contact_sheet.jpg.
Label ambiguity is visible: some `other`, `open`, `short` and `bridges` images look alike.

## Other
- ONNX file is 712 KB; weights are probably in a gitignored .onnx.data file.
- No board/sample IDs, so grouping can only use duplicate clusters.

## Shortcut probe (tools/shortcut_probe.py)
A random forest using only style features (intensity histogram, contrast, gradient and frequency energy; no defect shape) predicts the class with 70.9% accuracy, macro F1 0.68 (chance 12.5%). The ConvNeXt baseline scores 74.75% / 0.711. Most of the baseline may come from image style (likely source differences), not defect recognition.
Style clusters vs class: cluster 1 (smooth gray surface) holds all `clean` plus 53 cracks, 52 malformed_vias, 51 scratches; clusters 2-5 hold most bridges/open/short/other.
Caveat: part of this is legitimate (defect type does correlate with surface type). The tests that separate the two are in the plan: leave-one-source-out and style-matched evaluation.
