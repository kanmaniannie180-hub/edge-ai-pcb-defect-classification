<p align="center">
  <img src="assets/readme/banner.png" alt="PCB VisionGuard banner" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-training-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/ONNX%20Runtime-inference-005CED?logo=onnx&logoColor=white" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white" alt="Colab">
  <img src="https://img.shields.io/badge/classes-8-2ea44f" alt="8 classes">
</p>

<h3 align="center">🔍 Upload a PCB image → get the defect class, a confidence score and an auto-accept / review decision in ~15 ms on CPU.</h3>

---

## 📌 Table of contents

- [✨ Highlights](#-highlights)
- [🧩 The defect classes](#-the-defect-classes)
- [🏗️ System architecture](#️-system-architecture)
- [🗺️ Project workflow](#️-project-workflow)
- [🧪 Validation protocol](#-validation-protocol)
- [📊 Results](#-results)
- [⚡ Edge deployment with ONNX](#-edge-deployment-with-onnx)
- [🖥️ The dashboard](#️-the-dashboard)
- [🚀 Quick start](#-quick-start)
- [🔁 Reproduce the experiments](#-reproduce-the-experiments)
- [📁 Repository layout](#-repository-layout)
- [🛠️ Tech stack](#️-tech-stack)
- [🔭 Future work](#-future-work)

---

## ✨ Highlights

| | |
|---|---|
| 🧠 **5 architectures benchmarked** | ConvNeXt-Tiny, EfficientNet-B0, ResNet-50, MobileNetV3-Large and a DINOv2 linear probe, all on the same grouped folds |
| 🎯 **75.1% accuracy, 4.0M parameters** | EfficientNet-B0 on grouped 5-fold cross-validation, within 0.5 points of ConvNeXt-Tiny at 1/7 of the size |
| ⚡ **15 ms CPU inference** | ONNX Runtime, batch 1 – about 3× faster than PyTorch on the same CPU |
| ✅ **Bit-for-bit export check** | ONNX and PyTorch agree on 64 / 64 images (largest probability gap 0.000006) |
| 🧑‍🔧 **Human-in-the-loop** | Low-confidence predictions go to a reviewer; at 70% coverage accuracy rises to 90.7% |
| 🔬 **Leak-proof evaluation** | Duplicate-cluster grouping, a sealed 20% holdout and cross-source testing |
| 🔁 **Fully reproducible** | Every number in this README was rerun from scratch and matched to the third decimal |

---

## 🧩 The defect classes

<p align="center">
  <img src="assets/readme/defect_gallery.png" alt="One example image for each of the 8 defect classes" width="90%">
</p>

**632 images · 8 classes · 17 source files** (5 Carinthia `.npz` archives at 52×52 px and 12 zip archives from 21 px up to 2048 px). Every image is traced back to its source in `dataset_prepared/raw_manifest.csv`.

```mermaid
pie showData
    title Images per class
    "clean" : 100
    "other" : 100
    "cracks" : 90
    "scratches" : 80
    "bridges" : 76
    "malformed_vias" : 65
    "open" : 61
    "short" : 60
```

---

## 🏗️ System architecture

```mermaid
flowchart LR
    subgraph DATA["📦 Data layer"]
        A["dataset_raw<br/>12 zips + 5 npz"] --> B["prepare_raw.py<br/>unpack · normalise · provenance"]
        B --> C["audit_duplicates.py<br/>near-duplicate clusters"]
        C --> D["make_splits.py<br/>grouped holdout + 5 folds"]
    end

    subgraph TRAIN["🧠 Training · Google Colab T4"]
        D --> E["bench.py<br/>CV · cross-source · ablations"]
        E --> F["trust_analysis.py<br/>calibration · selective prediction"]
        D --> G["export_onnx_bench.py<br/>train EfficientNet-B0"]
    end

    subgraph EDGE["⚡ Edge inference · CPU"]
        G --> H[("efficientnet_b0_pcb.onnx<br/>16 MB")]
        H --> I["onnx_predictor.py<br/>ONNX Runtime"]
        I --> J["pcb_dashboard.py<br/>Streamlit UI"]
        I --> K["predict.py<br/>command line"]
        J --> L[("SQLite<br/>inspection history")]
    end

    style DATA fill:#eef6ff,stroke:#257de0
    style TRAIN fill:#fff4ec,stroke:#f47230
    style EDGE fill:#ecfbf5,stroke:#00b894
```

### 🔄 What happens when you inspect a board

```mermaid
sequenceDiagram
    autonumber
    actor Op as 👷 Operator
    participant UI as 🖥️ Streamlit dashboard
    participant P as ⚙️ ONNX predictor
    participant DB as 🗄️ SQLite history

    Op->>UI: Upload PCB image
    UI->>P: Raw image bytes
    P->>P: Decode → RGB → resize 224×224 → ImageNet normalise
    P->>P: ONNX Runtime forward pass (CPU)
    P-->>UI: Class, confidence, top-3, latency
    alt confidence ≥ threshold
        UI-->>Op: ✅ AUTO-ACCEPT
    else confidence < threshold
        UI-->>Op: 🟡 SEND TO REVIEW
        Op->>UI: Confirm or correct the label
    end
    UI->>DB: Log time, file, prediction, decision, review, latency
```

---

## 🗺️ Project workflow

The project ran as eleven phases, each with a clear output.

```mermaid
flowchart TB
    P0["🔎 P0 · Audit<br/>repo, data, baseline"] --> P1["🧹 P1 · Data & splits<br/>provenance, duplicates, grouped folds"]
    P1 --> P2["🧰 P2 · Training harness<br/>one script for every experiment"]
    P2 --> P3["🏁 P3 · Model screening<br/>5 architectures, same folds"]
    P3 --> P4["🧪 P4 · Ablations<br/>class weights, image views"]
    P4 --> P5["🛡️ P5 · Trust<br/>calibration, selective prediction"]
    P5 --> P6["⚡ P6 · ONNX export<br/>parity + latency benchmark"]
    P6 --> P7["🖥️ P7–P8 · Dashboard<br/>Streamlit + ONNX Runtime + SQLite"]
    P7 --> P9["📦 P9 · Ship<br/>docs, results, reproducibility rerun"]
    P9 --> P10["🎤 P10 · Demo<br/>live walkthrough"]

    classDef data fill:#eef6ff,stroke:#257de0,color:#191919
    classDef model fill:#fff4ec,stroke:#f47230,color:#191919
    classDef ship fill:#ecfbf5,stroke:#00b894,color:#191919
    class P0,P1,P2 data
    class P3,P4,P5 model
    class P6,P7,P9,P10 ship
```

---

## 🧪 Validation protocol

Small defect datasets are easy to over-score: near-identical crops of one board land in both train and test. This project closes that gap step by step.

```mermaid
flowchart LR
    A["632 images"] --> B{"Near-duplicate audit<br/>corr ≥ 0.98 incl. flips & rotations"}
    B --> C["Group IDs<br/>duplicates always stay together"]
    C --> D["🔒 Holdout · 20% · 127 images<br/>sealed for the final model"]
    C --> E["Train/val · 505 images"]
    E --> F["5 grouped, class-stratified folds"]
    F --> G["Inner validation split<br/>for early stopping"]
    E --> H["Cross-source test<br/>train on one source, test on another"]
```

- 🧷 **Grouped folds** – duplicates never straddle train and test.
- 🔒 **Sealed holdout** – 127 images kept untouched for the final, frozen model.
- 🎛️ **No test-fold peeking** – early stopping uses a validation split carved out of each training fold.
- 🌍 **Cross-source testing** – trains on one image source and tests on another, built in for the next round of data collection.
- 📏 **Honest metrics** – accuracy with Wilson 95% intervals, macro F1, per-class precision/recall and expected calibration error.

---

## 📊 Results

### 🏁 Model screening

<p align="center">
  <img src="assets/readme/model_screening.png" alt="Accuracy of five models on grouped 5-fold cross-validation" width="90%">
</p>

| Model | Accuracy | Macro F1 | Calibration error | Params | Train time (5 folds) |
|---|:---:|:---:|:---:|:---:|:---:|
| ConvNeXt-Tiny | **75.6%** | **0.729** | 0.085 | 27.8M | 6.8 min |
| ⭐ EfficientNet-B0 *(deployed)* | 75.1% | 0.720 | 0.099 | **4.0M** | 4.9 min |
| ResNet-50 | 73.9% | 0.707 | **0.081** | 23.5M | 5.7 min |
| MobileNetV3-Large | 72.5% | 0.705 | 0.087 | 4.2M | 4.0 min |
| DINOv2 ViT-S/14 (frozen, linear probe) | 68.3% | 0.653 | 0.083 | 22.1M | 3.0 min |

<sub>Grouped 5-fold CV on 505 images, 8 classes, benchmark recipe (25 epochs, AdamW, cosine schedule, label smoothing 0.1, class-weighted loss).</sub>

> 💡 **Why EfficientNet-B0?** It matches ConvNeXt-Tiny within half a point while being **7× smaller** – the right trade for a CPU / edge target.

### 🎯 Baseline and ablations

| Experiment | Accuracy | Macro F1 |
|---|:---:|:---:|
| 📐 Starting point: original recipe, ConvNeXt-Tiny (frozen backbone → fine-tune, early stopping) | 70.7% | 0.672 |
| 🚀 Improved benchmark recipe, ConvNeXt-Tiny | **75.6%** (+4.9 pts) | **0.729** |
| ⚖️ Benchmark recipe without class weights | 75.8% | 0.727 |
| 🔬 Within one source (Carinthia, 4 classes) | **98.5%** | **0.982** |

### 🧑‍🔧 Human-in-the-loop decisions

<p align="center">
  <img src="assets/readme/selective_prediction.png" alt="Accuracy rises as the least confident predictions are sent to review" width="90%">
</p>

The model's confidence is a useful signal (AUROC **0.87** for separating right from wrong answers). Routing the least confident predictions to a person lifts accuracy on everything the model handles alone:

| Model decides on | 100% | 90% | 80% | 70% | 60% | 50% |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Accuracy | 75.6% | 80.8% | 85.6% | **90.7%** | 94.4% | 96.4% |

<sub>ConvNeXt-Tiny, benchmark recipe, out-of-fold predictions on 505 images.</sub>

---

## ⚡ Edge deployment with ONNX

<p align="center">
  <img src="assets/readme/latency.png" alt="Median latency per image for PyTorch CPU, ONNX Runtime CPU and PyTorch GPU" width="90%">
</p>

| Check | Result |
|---|---|
| 📦 Model size | 16.1 MB (ONNX, opset 17, dynamic batch) |
| ✅ Parity with PyTorch | 64 / 64 identical predictions · max probability gap 0.000006 |
| ⚡ ONNX Runtime · CPU | **15.2 ms** median · 18.5 ms p95 · 64 images/s |
| 🐢 PyTorch · CPU | 48.2 ms median · 58.4 ms p95 · 20 images/s |
| 🎮 PyTorch · T4 GPU | 10.1 ms median · 14.8 ms p95 · 87 MB GPU memory |

<sub>Batch 1, after warm-up, 200 runs, measured on Google Colab.</sub>

> 🚫🔥 **No PyTorch at inference time.** The dashboard only needs `onnxruntime`, `opencv-python`, `numpy`, `pandas` and `streamlit`.

---

## 🖥️ The dashboard

| Feature | What it does |
|---|---|
| 📤 Upload | PNG, JPG, BMP or WebP |
| 🏷️ Prediction | Defect class, confidence and top-3 probabilities |
| 🚦 Decision | ✅ Auto-accept or 🟡 send to review, with an adjustable threshold slider |
| ✍️ Review | Reviewer confirms or corrects the label |
| 🗄️ History | Every inspection logged to SQLite with time, decision, review and latency |
| 📥 Export | Download the full history as CSV |
| ⏱️ Speed | Live inference time shown for every image |

---

## 🚀 Quick start

> 🪟 Windows PowerShell shown; on macOS/Linux use `source dash_env/bin/activate`.

**1️⃣ Clone and set up**

```powershell
git clone https://github.com/kanmaniannie180-hub/edge-ai-pcb-defect-classification.git
cd edge-ai-pcb-defect-classification
python -m venv dash_env
.\dash_env\Scripts\Activate.ps1
python -m pip install -r requirements_dashboard.txt
```

**2️⃣ Add the model**

```powershell
mkdir models
copy <path to model.onnx> models\efficientnet_b0_pcb.onnx
```

> The ONNX file is produced by `tools/export_onnx_bench.py` (see below) and kept out of git.

**3️⃣ Launch the dashboard** 🎉

```powershell
python -m streamlit run pcb_dashboard.py
```

Open **http://localhost:8501** and upload any image from `dataset_prepared/<class>/`.

**⌨️ Or classify from the command line**

```powershell
python predict.py board1.png board2.jpg --threshold 0.9
```

```text
board1.png: cracks (91.2%) -> AUTO
board2.jpg: scratches (63.5%) -> REVIEW
```

---

## 🔁 Reproduce the experiments

```bash
# 🧹 1. Data: unpack, audit duplicates, build grouped splits
python tools/prepare_raw.py --raw dataset_raw --out dataset_prepared
python tools/make_splits.py --root dataset_prepared --out data/splits

# 📐 2. Baseline: original recipe, grouped 5-fold CV
python tools/bench.py --data dataset_prepared --manifest data/splits/manifest.csv \
  --recipe original --models convnext_tiny --views orig --epochs 60 --tag baseline_original

# 🏁 3. Model screening
python tools/bench.py --data dataset_prepared --manifest data/splits/manifest.csv \
  --mode cv --models convnext_tiny,resnet50,efficientnet_b0,mobilenet_v3_large --views orig --tag screen_others

# 🌍 4. Cross-source test
python tools/bench.py --data dataset_prepared --manifest data/splits/manifest.csv \
  --mode xsource --train-family other --test-family carinthia \
  --classes cracks,malformed_vias,scratches --models convnext_tiny --views orig,harm --tag xs_o2c

# ⚡ 5. Train, export to ONNX, check parity, benchmark
python tools/export_onnx_bench.py --data dataset_prepared --manifest data/splits/manifest.csv \
  --model efficientnet_b0 --out results/export_effnet
```

🧾 Raw metrics, per-image predictions and summaries for every run live in [`results_final/`](results_final). Full tables: [`docs/RESULTS.md`](docs/RESULTS.md) · model card: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

---

## 📁 Repository layout

```text
edge-ai-pcb-defect-classification/
├── 🖥️ pcb_dashboard.py          Streamlit dashboard
├── ⚙️ onnx_predictor.py          ONNX Runtime inference + preprocessing
├── ⌨️ predict.py                 Command-line classifier
├── 🧰 tools/
│   ├── prepare_raw.py          Unpack raw archives with provenance
│   ├── audit_duplicates.py     Near-duplicate clustering
│   ├── make_splits.py          Grouped holdout + 5 folds
│   ├── bench.py                CV, cross-source and ablation runner
│   ├── trust_analysis.py       Calibration and selective prediction
│   └── export_onnx_bench.py    ONNX export, parity and latency
├── 📦 dataset_raw/              Original 17 source files
├── 🗂️ dataset_prepared/         632 images, one folder per class
├── ✂️ data/splits/manifest.csv  Groups, folds and holdout flags
├── 📊 results_final/            Every experiment's raw output
├── 📝 docs/                     Results tables and model card
└── 🔍 reports/                  Duplicate-audit report and grids
```

---

## 🛠️ Tech stack

| Layer | Tools |
|---|---|
| 🧠 Modelling | PyTorch, torchvision, DINOv2 (torch.hub) |
| ⚡ Inference | ONNX, ONNX Runtime (CPU) |
| 🖼️ Images | OpenCV, Pillow |
| 📈 Analysis | NumPy, pandas, Matplotlib |
| 🖥️ App | Streamlit, SQLite |
| ☁️ Compute | Google Colab (NVIDIA T4) |

---

## 🔭 Future work

| | Next step |
|---|---|
| 🌍 | **Multi-source generalisation** – collect more images per source and add leave-one-source-out evaluation, so the model transfers across cameras and labs |
| 🔒 | **Final holdout evaluation** – score the frozen model once on the sealed 127-image holdout |
| 🎚️ | **Threshold calibration** – tune the auto-accept threshold for EfficientNet-B0 from out-of-fold predictions |
| 🔥 | **Grad-CAM explanations** – heatmaps showing which region drove each prediction |
| 🚫 | **Unknown-defect rejection** – flag images that belong to none of the 8 classes |
| 🐳 | **REST API + Docker** – package the predictor as a container for factory-line integration |
| 📟 | **On-device benchmarks** – measure latency on Raspberry Pi / Jetson-class hardware |

---

<p align="center">
  Built with ❤️ for reliable, explainable PCB inspection at the edge.<br>
  ⭐ If this project helped you, consider giving it a star!
</p>
