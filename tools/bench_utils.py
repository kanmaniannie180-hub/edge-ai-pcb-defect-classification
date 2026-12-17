"""Torch-free helpers for the benchmark: manifest loading, image views, metrics, calibration error."""
import numpy as np, pandas as pd, cv2
from pathlib import Path

def load_manifest(data_dir, manifest_csv):
    """Manifest from make_splits.py + provenance parsed from file names (<source>__<archive>__<name>.png)."""
    m = pd.read_csv(manifest_csv); data_dir = Path(data_dir)
    names = [Path(str(p).replace("\\", "/")).name for p in m.path]          # works for Windows-made manifests on Linux
    m["file"] = [str(data_dir / c / n) for c, n in zip(m.cls, names)]
    miss = [f for f in m.file if not Path(f).exists()]
    if miss: raise SystemExit(f"{len(miss)} image files not found, e.g. {miss[0]}\nCheck --data points at dataset_prepared.")
    m["source"] = [n.split("__")[0] for n in names]
    m["family"] = np.where(m.source == "carinthia", "carinthia", "other")
    return m

def _resize(im, w, h):
    down = (w / im.shape[1]) < 1 and (h / im.shape[0]) < 1
    return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA if down else cv2.INTER_CUBIC)

def read_view(file, view, size=224, low=52):
    """view 'orig': resize to size. view 'harm': first reduce to low x low, then up to size,
    so every image has the same (low) effective sharpness -> blur/scale can't reveal the source."""
    im = cv2.imread(file, cv2.IMREAD_COLOR)
    if im is None: raise IOError(file)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if view == "harm": im = _resize(im, low, low)
    elif view != "orig": raise ValueError(view)
    return _resize(im, size, size)

def ece(probs, y, bins=15):
    conf = probs.max(1); pred = probs.argmax(1); acc = (pred == y).astype(float); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)

def metrics(y, pred, probs, classes):
    K = len(classes); cm = np.zeros((K, K), int)
    for t, p in zip(y, pred): cm[t, p] += 1
    tp = np.diag(cm).astype(float); prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    lo, hi = wilson(int(tp.sum()), len(y))
    return dict(n=int(len(y)), accuracy=float(tp.sum() / len(y)), acc_ci=[lo, hi], macro_f1=float(f1.mean()),
                ece=ece(probs, y), per_class={c: dict(precision=float(prec[i]), recall=float(rec[i]), f1=float(f1[i]), n=int(cm[i].sum()))
                                              for i, c in enumerate(classes)}, confusion=cm.tolist())

def cv_splits(df, folds):
    tv = df[df.role == "trainval"]
    for f in folds: yield f, tv[tv.fold != f], tv[tv.fold == f]
