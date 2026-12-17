"""Build leakage-safe splits: 20% holdout + 5 CV folds over the rest, grouped by duplicate cluster, stratified by class.
Also writes `style_cluster` (pseudo-source, k-means on style features) for a leave-one-source-out robustness test.
Usage: python tools/make_splits.py --root <folder> --out data/splits [--seed 42]"""
import argparse, sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from audit_duplicates import list_images, find_pairs, clusters
from style_features import style_vec
from np_ml import kmeans, stratified_group_kfold

def build(root, seed=42, thr=0.99, cap=10, k_style=6, folds=5):
    df = list_images(root)
    df["group"] = clusters(len(df), find_pairs(df, thr))
    big = df.group.map(df.group.value_counts()) > cap          # featureless look-alikes (e.g. blank 'clean'): don't chain them
    df.loc[big, "group"] = -(np.arange(big.sum()) + 1)
    S = np.array([style_vec(p) for p in df.path]); S = (S - S.mean(0)) / (S.std(0) + 1e-6)
    df["style_cluster"] = kmeans(S, k_style, seed)
    y, g = df.cls.to_numpy(dtype=object), df.group.to_numpy()
    hold = stratified_group_kfold(y, g, 5, seed)            # fold 0 of 5 = 20% holdout
    df["role"] = np.where(hold == 0, "holdout", "trainval"); df["fold"] = -1
    tv = (df.role == "trainval").values
    df.loc[tv, "fold"] = stratified_group_kfold(y[tv], g[tv], folds, seed)
    return df

def check(df):
    g = df.groupby("group").role.nunique(); assert (g[g.index >= 0] == 1).all(), "group spans holdout and trainval"
    for f in range(df.fold.max() + 1):
        tr, va = df[(df.role == "trainval") & (df.fold != f)], df[df.fold == f]
        assert not (set(tr.group[tr.group >= 0]) & set(va.group[va.group >= 0])), f"fold {f} leaks"
    assert df[df.role == "holdout"].fold.eq(-1).all()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", default="data/splits")
    ap.add_argument("--seed", type=int, default=42); a = ap.parse_args()
    df = build(a.root, a.seed); check(df); Path(a.out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(a.out) / "manifest.csv", index=False)
    print("OK: no group overlap.\n", pd.crosstab(df.cls, [df.role, df.fold]).to_string())
    print("\nstyle cluster x class:\n", pd.crosstab(df.cls, df.style_cluster).to_string())
