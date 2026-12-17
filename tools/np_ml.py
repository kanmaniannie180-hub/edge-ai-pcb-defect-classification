"""Tiny numpy-only ML helpers (no scikit-learn: it can be blocked by Windows Application Control)."""
import numpy as np

def stratified_kfold(y, k, seed=0):
    rng = np.random.RandomState(seed); fold = np.zeros(len(y), int)
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0]); fold[idx] = np.arange(len(idx)) % k
    return fold

def stratified_group_kfold(y, groups, k, seed=0):
    """Greedy: whole groups go to one fold; class mix kept balanced. Returns fold id per sample."""
    rng = np.random.RandomState(seed); y = np.asarray(y); classes = np.unique(y)
    ug = np.unique(groups); order = rng.permutation(len(ug))
    cnt = {g: np.array([(y[groups == g] == c).sum() for c in classes]) for g in ug}
    ug = sorted(ug[order], key=lambda g: -cnt[g].std())
    tot = np.array([(y == c).sum() for c in classes], float); fc = np.zeros((k, len(classes))); out = {}
    for g in ug:
        best, bs = 0, 1e18
        for f in range(k):
            t = fc.copy(); t[f] += cnt[g]; sc = (t / tot).std(axis=0).mean() + 1e-3 * t[f].sum() / tot.sum()
            if sc < bs: best, bs = f, sc
        fc[best] += cnt[g]; out[g] = best
    return np.array([out[g] for g in groups])

def kmeans(X, k, seed=0, n_init=10, iters=60):
    rng = np.random.RandomState(seed); best = (1e18, None)
    for _ in range(n_init):
        C = [X[rng.randint(len(X))]]
        for _ in range(k - 1):
            d = np.min([((X - c) ** 2).sum(1) for c in C], axis=0); C.append(X[rng.choice(len(X), p=d / d.sum())])
        C = np.array(C)
        for _ in range(iters):
            lab = ((X[:, None] - C[None]) ** 2).sum(2).argmin(1)
            C = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        inertia = ((X - C[lab]) ** 2).sum()
        if inertia < best[0]: best = (inertia, lab)
    return best[1]

def knn_predict(Xtr, ytr, Xte, k=5):
    d = ((Xte[:, None] - Xtr[None]) ** 2).sum(2); nn = np.argsort(d, 1)[:, :k]; out = []
    for row in nn:
        v, c = np.unique(ytr[row], return_counts=True); out.append(v[c.argmax()])
    return np.array(out)

def softmax_fit_predict(Xtr, ytr, Xte, classes, iters=800, lr=0.3, l2=1e-2):
    Y = (ytr[:, None] == classes[None]).astype(float); W = np.zeros((Xtr.shape[1] + 1, len(classes)))
    A = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    for _ in range(iters):
        Z = A @ W; Z -= Z.max(1, keepdims=True); P = np.exp(Z); P /= P.sum(1, keepdims=True)
        W -= lr * (A.T @ (P - Y) / len(A) + l2 * W)
    return classes[(np.hstack([Xte, np.ones((len(Xte), 1))]) @ W).argmax(1)]

def macro_f1(y, p):
    f = []
    for c in np.unique(y):
        tp = ((y == c) & (p == c)).sum(); pr = tp / max((p == c).sum(), 1); rc = tp / max((y == c).sum(), 1)
        f.append(0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
    return float(np.mean(f))
