"""Benchmark harness: several backbones x image views, same grouped splits, same protocol.
  CV on trainval folds:   python tools/bench.py --data dataset_prepared --manifest data/splits/manifest.csv --models convnext_tiny,resnet50 --views orig,harm
  Cross-source test:      ... --mode xsource --train-family carinthia --test-family other --classes cracks,malformed_vias,scratches
  Within one source:      ... --mode cv --family carinthia --classes clean,cracks,malformed_vias,scratches
  Quick pipeline check:   ... --smoke
  Holdout (ONCE, at the end): ... --mode final --confirm-holdout
No checkpoint picking on the evaluation data: fixed epoch count, last epoch is reported."""
import argparse, json, time, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from bench_utils import load_manifest, read_view, metrics, cv_splits

def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--manifest", required=True); ap.add_argument("--out", default="results")
    ap.add_argument("--mode", choices=["cv", "xsource", "final"], default="cv")
    ap.add_argument("--models", default="convnext_tiny,resnet50,efficientnet_b0,mobilenet_v3_large")
    ap.add_argument("--views", default="orig,harm"); ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--classes", default=""); ap.add_argument("--family", default="")
    ap.add_argument("--train-family", default="carinthia"); ap.add_argument("--test-family", default="other")
    ap.add_argument("--tag", default=""); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--confirm-holdout", action="store_true")
    return ap.parse_args()

def make_model(name, n):
    import torch.nn as nn; from torchvision import models as M
    if name == "convnext_tiny":
        m = M.convnext_tiny(weights=M.ConvNeXt_Tiny_Weights.DEFAULT); m.classifier[2] = nn.Linear(m.classifier[2].in_features, n)
    elif name == "resnet50":
        m = M.resnet50(weights=M.ResNet50_Weights.IMAGENET1K_V2); m.fc = nn.Linear(m.fc.in_features, n)
    elif name == "efficientnet_b0":
        m = M.efficientnet_b0(weights=M.EfficientNet_B0_Weights.DEFAULT); m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    elif name == "mobilenet_v3_large":
        m = M.mobilenet_v3_large(weights=M.MobileNet_V3_Large_Weights.DEFAULT); m.classifier[3] = nn.Linear(m.classifier[3].in_features, n)
    else: raise ValueError(name)
    return m

class Cache:                                   # decode each (file, view) once
    def __init__(s, size): s.d, s.size = {}, size
    def get(s, f, view):
        k = (f, view)
        if k not in s.d: s.d[k] = read_view(f, view, s.size)
        return s.d[k]

def train_eval(tr, ev, classes, model_name, view, a, cache, device):
    import torch, torch.nn as nn, torchvision.transforms as T
    from torch.utils.data import Dataset, DataLoader
    from PIL import Image
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    ci = {c: i for i, c in enumerate(classes)}
    ytr = np.array([ci[c] for c in tr.cls]); yev = np.array([ci[c] for c in ev.cls])
    norm = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    aug = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomAffine(10, translate=(.05, .05), scale=(.9, 1.1)), T.ColorJitter(.2, .2)])
    class DS(Dataset):
        def __init__(s, files, y, train): s.f, s.y, s.t = list(files), y, train
        def __len__(s): return len(s.f)
        def __getitem__(s, i):
            im = Image.fromarray(cache.get(s.f[i], view)); im = aug(im) if s.t else im
            return norm(im), int(s.y[i])
    dl = DataLoader(DS(tr.file, ytr, True), batch_size=a.bs, shuffle=True, num_workers=0, drop_last=len(tr) > a.bs)
    el = DataLoader(DS(ev.file, yev, False), batch_size=32, shuffle=False, num_workers=0)
    model = make_model(model_name, len(classes)).to(device)
    cnt = np.bincount(ytr, minlength=len(classes)).astype(float); w = torch.tensor(cnt.sum() / np.maximum(cnt, 1) / len(classes), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(dl))
    cuda = device.type == "cuda"; scaler = torch.amp.GradScaler(enabled=cuda); t0 = time.time()
    for ep in range(a.epochs):
        model.train(); tot = 0.0
        for x, y in dl:
            x, y = x.to(device), y.to(device); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=cuda): loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tot += loss.item() * len(y)
        if ep % 5 == 0 or ep == a.epochs - 1: print(f"    epoch {ep+1}/{a.epochs} train loss {tot/len(tr):.3f}", flush=True)
    model.eval(); P = []
    with torch.no_grad():
        for x, _ in el: P.append(torch.softmax(model(x.to(device)).float(), 1).cpu().numpy())
    return np.concatenate(P), yev, time.time() - t0, sum(p.numel() for p in model.parameters())

def main():
    a = get_args(); import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", device)
    df = load_manifest(a.data, a.manifest)
    if a.classes: df = df[df.cls.isin(a.classes.split(","))]
    if a.family: df = df[df.family == a.family]
    if a.smoke: df = df.groupby("cls", group_keys=False).head(10); a.epochs = 1; a.folds = a.folds.split(",")[0]
    classes = sorted(df.cls.unique()); folds = [int(f) for f in a.folds.split(",")]
    tag = a.tag or (a.mode + ("_smoke" if a.smoke else "")); out = Path(a.out) / tag; out.mkdir(parents=True, exist_ok=True)
    if a.mode == "final":
        if not a.confirm_holdout: raise SystemExit("final mode opens the holdout. Add --confirm-holdout only when the model/config is frozen.")
        jobs = [("holdout", df[df.role == "trainval"], df[df.role == "holdout"])]
    elif a.mode == "xsource":
        jobs = [(f"{a.train_family}->{a.test_family}", df[df.family == a.train_family], df[df.family == a.test_family])]
    else: jobs = [(f"fold{f}", tr, ev) for f, tr, ev in cv_splits(df, folds)]
    cache = Cache(a.size); rows = []
    for mn in a.models.split(","):
        for view in a.views.split(","):
            oof = []; secs = 0; npar = 0
            for name, tr, ev in jobs:
                print(f"[{mn} | {view} | {name}] train {len(tr)} / eval {len(ev)}", flush=True)
                P, y, s, npar = train_eval(tr, ev, classes, mn, view, a, cache, device); secs += s
                d = ev[["file", "cls", "source", "family"]].copy(); d["job"] = name; d["pred"] = [classes[i] for i in P.argmax(1)]
                for i, c in enumerate(classes): d["p_" + c] = P[:, i]
                oof.append(d)
            D = pd.concat(oof); D.to_csv(out / f"{mn}__{view}__predictions.csv", index=False)
            yy = np.array([classes.index(c) for c in D.cls]); pp = np.array([classes.index(c) for c in D.pred]); PP = D[["p_" + c for c in classes]].values
            m = metrics(yy, pp, PP, classes); m.update(model=mn, view=view, mode=a.mode, params_m=npar / 1e6, train_seconds=secs, epochs=a.epochs)
            m["by_family"] = {f: metrics(yy[D.family.values == f], pp[D.family.values == f], PP[D.family.values == f], classes)["accuracy"] for f in D.family.unique()}
            json.dump(m, open(out / f"{mn}__{view}__metrics.json", "w"), indent=1)
            rows.append(dict(model=mn, view=view, n=m["n"], accuracy=round(m["accuracy"], 4), macro_f1=round(m["macro_f1"], 4), ece=round(m["ece"], 4),
                             params_M=round(npar / 1e6, 1), minutes=round(secs / 60, 1), **{f"acc_{k}": round(v, 3) for k, v in m["by_family"].items()}))
            print("  ->", rows[-1], flush=True)
    S = pd.DataFrame(rows); S.to_csv(out / "summary.csv", index=False); print("\n", S.to_string(index=False)); print("saved to", out)

if __name__ == "__main__": main()
