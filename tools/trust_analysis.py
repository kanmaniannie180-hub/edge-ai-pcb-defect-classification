"""P5 trust checks from saved out-of-fold predictions (numpy only, no GPU).
1) Calibration: ECE raw vs temperature-scaled. Temperature is fitted on 4 folds and applied to the 5th (cross-fitted).
2) Selective prediction: accuracy when the model abstains on its least-confident images (risk-coverage).
3) Misclassification detection: AUROC of max-softmax for correct vs wrong predictions.
Usage: python tools/trust_analysis.py results_final/cv_convnext/convnext_tiny__orig__predictions.csv"""
import sys, numpy as np, pandas as pd

def ece(P, y, bins=15):
    conf = P.max(1); acc = (P.argmax(1) == y).astype(float); e = 0.0
    for a, b in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > a) & (conf <= b)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)

def nll(P, y): return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean())

def apply_T(P, T):
    L = np.log(np.clip(P, 1e-12, 1)) / T; L -= L.max(1, keepdims=True); E = np.exp(L); return E / E.sum(1, keepdims=True)

def fit_T(P, y):
    grid = np.exp(np.linspace(np.log(0.05), np.log(10), 200))
    return float(grid[np.argmin([nll(apply_T(P, t), y) for t in grid])])

def auroc(score, label):
    order = np.argsort(score); r = np.empty(len(score)); r[order] = np.arange(1, len(score) + 1)
    pos = label.astype(bool); n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")

if __name__ == "__main__":
    D = pd.read_csv(sys.argv[1]); classes = sorted(D.cls.unique())
    P = D[["p_" + c for c in classes]].to_numpy(); y = np.array([classes.index(c) for c in D.cls])
    fold = D.job.str.replace("fold", "").astype(int).to_numpy()
    correct = (P.argmax(1) == y)
    print(f"n = {len(y)}, accuracy {correct.mean():.3f}")
    print(f"\n1) Calibration (ECE, lower is better)")
    print(f"   raw: {ece(P, y):.3f}   NLL {nll(P, y):.3f}")
    Pc = np.zeros_like(P); Ts = []
    for f in np.unique(fold):
        T = fit_T(P[fold != f], y[fold != f]); Ts.append(T); Pc[fold == f] = apply_T(P[fold == f], T)
    print(f"   temperature scaling (cross-fitted, T per fold {np.round(Ts, 2).tolist()}): ECE {ece(Pc, y):.3f}   NLL {nll(Pc, y):.3f}")
    conf = P.max(1)
    print(f"\n2) Selective prediction: abstain on the least-confident images")
    order = np.argsort(-conf)
    for cov in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        k = int(round(cov * len(y))); keep = order[:k]
        print(f"   keep {int(cov*100):3d}% ({k:3d} images): accuracy {correct[keep].mean():.3f}   threshold on confidence {conf[order[k-1]]:.3f}")
    print(f"\n3) Can max-softmax detect its own errors? AUROC {auroc(conf, correct):.3f} (0.5 = chance, 1.0 = perfect)")
    print(f"   raw confidence of correct predictions: mean {conf[correct].mean():.3f}; wrong: mean {conf[~correct].mean():.3f}")
    print(f"\n4) Accuracy by source family:")
    for fam in D.family.unique():
        m = (D.family == fam).to_numpy(); print(f"   {fam:10s} n={m.sum():3d}  accuracy {correct[m].mean():.3f}  ECE raw {ece(P[m], y[m]):.3f}  ECE scaled {ece(Pc[m], y[m]):.3f}")
