"""P6: train the chosen model on TRAINVAL only (holdout untouched), export to ONNX, check parity, benchmark.
Parity uses trainval images only (no holdout). Speed is batch 1, after warm-up, on the hardware it runs on.
Usage (Colab): python tools/export_onnx_bench.py --data dataset_prepared --manifest data/splits/manifest.csv --model efficientnet_b0 --out results/export_effnet
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
from bench import make_model
from bench_utils import load_manifest, read_view

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--manifest", required=True)
ap.add_argument("--model", default="efficientnet_b0"); ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--out", default="results/export"); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--bench-runs", type=int, default=200)
ap.add_argument("--reuse", action="store_true", help="load out/model.pt instead of retraining")
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", dev, flush=True)

# ---------- data: trainval only ----------
m = load_manifest(a.data, a.manifest)
classes = sorted(m.cls.unique()); ci = {c: i for i, c in enumerate(classes)}
tv = m[m.role == "trainval"].reset_index(drop=True)
y = np.array([ci[c] for c in tv.cls]); K = len(classes)
norm = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
aug = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomAffine(10, translate=(.05, .05), scale=(.9, 1.1)), T.ColorJitter(.2, .2)])
cache = {}
def img(f):
    if f not in cache: cache[f] = read_view(f, "orig", 224)
    return cache[f]
class DS(Dataset):
    def __init__(s, files, ys, train): s.f, s.y, s.t = list(files), ys, train
    def __len__(s): return len(s.f)
    def __getitem__(s, i):
        im = Image.fromarray(img(s.f[i]))
        if s.t: im = aug(im)
        return norm(im), int(s.y[i])
dl = DataLoader(DS(tv.file, y, True), batch_size=16, shuffle=True, num_workers=0, drop_last=True)

# ---------- train (same settings as the benchmark recipe) ----------
model = make_model(a.model, K).to(dev)
cnt = np.bincount(y, minlength=K).astype(float); w = torch.tensor(cnt.sum() / np.maximum(cnt, 1) / K, dtype=torch.float32, device=dev)
crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(dl))
cuda = dev.type == "cuda"; scaler = torch.amp.GradScaler(enabled=cuda); t0 = time.time()
if a.reuse and (out / "model.pt").exists():
    model.load_state_dict(torch.load(out / "model.pt", map_location=dev)); print("reused saved weights", flush=True); a.epochs = 0
for ep in range(a.epochs):
    model.train(); tot = 0.0
    for x, yy in dl:
        x, yy = x.to(dev), yy.to(dev); opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, enabled=cuda): loss = crit(model(x), yy)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tot += loss.item() * len(yy)
    if ep % 5 == 0 or ep == a.epochs - 1: print(f"  epoch {ep+1}/{a.epochs} loss {tot/len(tv):.3f}", flush=True)
train_min = (time.time() - t0) / 60
if not a.reuse or not (out / "model.pt").exists(): torch.save(model.state_dict(), out / "model.pt")

# ---------- export ONNX ----------
import onnx, onnxruntime as ort
model.eval().cpu()
onnx_path = out / "model.onnx"
torch.onnx.export(model, torch.randn(1, 3, 224, 224), str(onnx_path), input_names=["image"], output_names=["logits"],
                  dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
onnx.checker.check_model(str(onnx_path)); print("exported:", onnx_path, flush=True)

# ---------- parity on 64 trainval images ----------
rng = np.random.RandomState(0); idx = rng.choice(len(tv), min(64, len(tv)), replace=False)
X = torch.stack([norm(Image.fromarray(img(tv.file[i]))) for i in idx])
with torch.no_grad(): P_t = torch.softmax(model(X), 1).numpy()
providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if cuda and "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
sess = ort.InferenceSession(str(onnx_path), providers=providers)
P_o = np.concatenate([torch.softmax(torch.from_numpy(sess.run(None, {"image": X[i:i+16].numpy()})[0]), 1).numpy() for i in range(0, len(X), 16)])
parity = dict(argmax_agreement=float((P_t.argmax(1) == P_o.argmax(1)).mean()), max_abs_prob_diff=float(np.abs(P_t - P_o).max()), n=int(len(X)))
print("parity:", parity, flush=True)

# ---------- benchmark: batch 1, after warm-up ----------
def bench(fn, sync=None):
    x1 = torch.randn(1, 3, 224, 224)
    for _ in range(20): fn(x1)
    if sync: sync()
    ts = []
    for _ in range(a.bench_runs):
        t = time.perf_counter(); fn(x1)
        if sync: sync()
        ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts); return dict(p50_ms=round(float(np.median(ts)), 2), p95_ms=round(float(np.percentile(ts, 95)), 2), throughput_per_s=round(1000 / ts.mean(), 1))
res = {"model": a.model, "trainval_images": int(len(tv)), "train_minutes": round(train_min, 1), "hardware": str(dev),
       "size_MB": {"pytorch_state_dict": round(os.path.getsize(out / "model.pt") / 1e6, 2), "onnx": round(os.path.getsize(onnx_path) / 1e6, 2)},
       "parity": parity, "latency": {}}
with torch.no_grad():
    res["latency"]["pytorch_cpu"] = bench(lambda x: model(x))
    if cuda:
        gm = make_model(a.model, K).to(dev); gm.load_state_dict(torch.load(out / "model.pt", map_location=dev)); gm.eval()
        torch.cuda.reset_peak_memory_stats()
        res["latency"]["pytorch_gpu"] = bench(lambda x: gm(x.to(dev)), sync=torch.cuda.synchronize)
        res["pytorch_gpu_peak_mem_MB"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
ort_cpu = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
res["latency"]["onnxruntime_cpu"] = bench(lambda x: ort_cpu.run(None, {"image": x.numpy()}))
if "CUDAExecutionProvider" in ort.get_available_providers():
    ort_gpu = ort.InferenceSession(str(onnx_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    res["latency"]["onnxruntime_gpu"] = bench(lambda x: ort_gpu.run(None, {"image": x.numpy()}))
    res["onnxruntime_providers_used"] = ort_gpu.get_providers()
json.dump(res, open(out / "export_results.json", "w"), indent=1)
print(json.dumps(res, indent=1))
