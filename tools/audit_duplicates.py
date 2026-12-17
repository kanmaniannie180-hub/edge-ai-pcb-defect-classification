"""Find exact and near-duplicate images (incl. flipped/rotated copies) and cluster them.

Usage:  python tools/audit_duplicates.py --root <folder> --out reports
<root> may be  class/img.png  or  split/class/img.png  (the class is always the parent folder name;
the split, if present, is the grandparent when it is train/val/test).
Outputs: reports/dup_pairs.csv, reports/dup_clusters.csv, reports/dup_grid_XX.jpg (for eyeballing).
"""
import argparse, hashlib, itertools, json
from pathlib import Path
import numpy as np, cv2, pandas as pd

EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".jfif"}
SPLITS = {"train", "val", "valid", "test"}
SKIP = {"reports", "tools", "data", "tests_new", ".git"}


def list_images(root):
    root = Path(root)
    if not root.is_dir():
        raise SystemExit(f"ERROR: folder not found: {root.resolve()}\nCheck the name with:  dir  (from the repo folder)")
    allf = [p for p in root.rglob("*") if p.is_file()]
    ext = {}
    for p in allf:
        ext[p.suffix.lower()] = ext.get(p.suffix.lower(), 0) + 1
    print(f"[list_images] {root.resolve()}: {len(allf)} files; extensions: {ext}")
    rows = []
    for p in sorted(allf):
        rel = p.relative_to(root).parts
        if p.suffix.lower() in EXT and len(rel) > 1 and rel[0] not in SKIP:
            split = p.parent.parent.name if p.parent.parent.name in SPLITS else ""
            rows.append(dict(path=str(p), cls=p.parent.name, split=split))
    if not rows:
        raise SystemExit("ERROR: no images found as <root>/<class>/<image>. Images directly in the root folder are ignored. "
                         "Tell me the output of:  dir <root>   and   dir <root>\\*")
    df = pd.DataFrame(rows)
    print(f"[list_images] {len(df)} images, classes: {df.cls.value_counts().to_dict()}")
    return df


def vec(img, n=32):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def variants(img):  # 8 symmetries
    out = []
    for k in range(4):
        r = np.rot90(img, k)
        out += [r, r[:, ::-1]]
    return out


def find_pairs(df, thr):
    V, V8 = [], []
    for p in df.path:
        im = cv2.imread(p)
        V.append(vec(im).ravel())
        V8.append(np.stack([vec(np.ascontiguousarray(v)).ravel() for v in variants(im)]))
    V = np.array(V); V8 = np.array(V8)            # (N,1024), (N,8,1024)
    pairs = []
    for i in range(len(V)):
        sims = np.einsum("vd,nd->nv", V8[i], V).max(1)   # best symmetry per other image
        for j in np.where(sims >= thr)[0]:
            if j > i:
                pairs.append((i, int(j), float(sims[j])))
    return pairs


def clusters(n, pairs):
    parent = list(range(n))
    def f(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b, _ in pairs:
        parent[f(a)] = f(b)
    return [f(i) for i in range(n)]


def grid(paths, labels, out, size=160):
    tiles = []
    for p, l in zip(paths, labels):
        im = cv2.resize(cv2.imread(p), (size, size))
        cv2.putText(im, l, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        tiles.append(im)
    cv2.imwrite(out, np.hstack(tiles))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", default="reports")
    ap.add_argument("--thr", type=float, default=0.95, help="correlation threshold for near-duplicate")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
    df = list_images(a.root)
    df["md5"] = [hashlib.md5(open(p, "rb").read()).hexdigest() for p in df.path]
    pairs = find_pairs(df, a.thr)
    df["cluster"] = clusters(len(df), pairs)
    sizes = df.cluster.map(df.cluster.value_counts())
    pr = pd.DataFrame([dict(a=df.path[i], b=df.path[j], sim=round(s, 4),
                            cls_a=df.cls[i], cls_b=df.cls[j], split_a=df.split[i], split_b=df.split[j],
                            exact=df.md5[i] == df.md5[j]) for i, j, s in pairs])
    pr.to_csv(out / "dup_pairs.csv", index=False)
    df[sizes > 1].sort_values("cluster").to_csv(out / "dup_clusters.csv", index=False)
    multi = df[sizes > 1]
    cross = multi.groupby("cluster").split.nunique().gt(1).sum() if df.split.any() else None
    conflict = multi.groupby("cluster").cls.nunique().gt(1).sum()
    summary = dict(images=len(df), pairs=len(pairs), exact_pairs=int(pr.exact.sum()) if len(pr) else 0,
                   clusters_with_dups=int(multi.cluster.nunique()), images_in_dup_clusters=len(multi),
                   clusters_crossing_splits=None if cross is None else int(cross),
                   clusters_with_conflicting_labels=int(conflict), threshold=a.thr)
    json.dump(summary, open(out / "dup_summary.json", "w"), indent=2); print(summary)
    for k, (cid, g) in enumerate(itertools.islice(multi.groupby("cluster"), 24)):
        g = g.head(6)
        grid(list(g.path), [f"{c}/{s}" for c, s in zip(g.cls, g.split)], str(out / f"dup_grid_{k:02d}.jpg"))
