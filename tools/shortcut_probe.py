"""Can a model guess the class from image STYLE alone (histogram/contrast/frequency, no defect shape)?
If accuracy is far above chance, classes are tied to image source/style and a CNN may be taking a shortcut.
numpy-only (kNN and softmax regression, 5-fold). Usage: python tools/shortcut_probe.py --root <folder>"""
import argparse, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from audit_duplicates import list_images
from style_features import style_vec
from np_ml import stratified_kfold, knn_predict, softmax_fit_predict, macro_f1

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args()
    df = list_images(a.root); X = np.array([style_vec(p) for p in df.path]); y = df.cls.to_numpy(dtype=object); cl = np.unique(y)
    fold = stratified_kfold(y, 5); P = {"kNN(k=5)": np.empty(len(y), object), "softmax": np.empty(len(y), object)}
    for f in range(5):
        tr, te = fold != f, fold == f; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
        P["kNN(k=5)"][te] = knn_predict(A, y[tr], B); P["softmax"][te] = softmax_fit_predict(A, y[tr], B, cl)
    maj = max((y == c).mean() for c in cl)
    for n, p in P.items():
        print(f"{n:9s} style-only accuracy {np.mean(p == y):.3f} | macro F1 {macro_f1(y, p):.3f}")
    print(f"majority baseline {maj:.3f} | chance {1/len(cl):.3f}")
    best = max(P.values(), key=lambda p: macro_f1(y, p))
    for c in cl: print(f"  {c:16s} recall {np.mean(best[y == c] == c):.2f}  (n={int((y == c).sum())})")
