"""Helper functions for Unit 2 lab (collaborative filtering on a small synthetic data set).

Every function is short and is opened step by step inside Unit_02_Lab.ipynb.
"""
import numpy as np
def make_data(seed=42, nu=100, ni=50, rank=3, density=0.35):
    rng = np.random.default_rng(seed)
    U = rng.normal(size=(nu, rank)); V = rng.normal(size=(ni, rank))
    ubias = rng.normal(0, 0.6, size=nu)[:, None]            # some users rate generously, some harshly
    true = 3.4 + ubias + 1.2 * (U @ V.T) / np.sqrt(rank) + rng.normal(0, 0.25, size=(nu, ni))
    true = np.clip(np.round(true), 1, 5)
    mask = rng.random((nu, ni)) < density
    idx = np.argwhere(mask); rng.shuffle(idx)
    ntest = int(0.2 * len(idx)); test, train = idx[:ntest], idx[ntest:]
    R = np.full((nu, ni), np.nan)
    for u, i in train: R[u, i] = true[u, i]
    return true, R, train, test

def user_sim(R, kind="pearson", min_common=3):
    nu = R.shape[0]; M = ~np.isnan(R); S = np.zeros((nu, nu))
    for u in range(nu):
        for v in range(nu):
            m = M[u] & M[v]
            if u == v or m.sum() < max(min_common, 2): continue
            a, b = R[u, m], R[v, m]
            if kind == "pearson": a, b = a - a.mean(), b - b.mean()
            d = np.sqrt((a * a).sum() * (b * b).sum())
            S[u, v] = 0 if d == 0 else (a * b).sum() / d
    return S

def predict_user(R, S, u, i, k, centred=True):
    M = ~np.isnan(R); umean = np.nanmean(R[u]) if M[u].any() else np.nanmean(R)
    cand = sorted([v for v in range(R.shape[0]) if M[v, i] and S[u, v] > 0], key=lambda v: -S[u, v])[:k]
    if not cand: return umean
    s = np.array([S[u, v] for v in cand])
    if centred:
        d = np.array([R[v, i] - np.nanmean(R[v]) for v in cand]); return np.clip(umean + (s * d).sum() / s.sum(), 1, 5)
    return np.clip((s * np.array([R[v, i] for v in cand])).sum() / s.sum(), 1, 5)

def item_sim(R):
    ni = R.shape[1]; M = ~np.isnan(R); um = np.array([np.nanmean(r) if (~np.isnan(r)).any() else np.nanmean(R) for r in R])
    C = R - um[:, None]; S = np.zeros((ni, ni))
    for i in range(ni):
        for j in range(ni):
            m = M[:, i] & M[:, j]
            if i == j or m.sum() < 2: continue
            a, b = C[m, i], C[m, j]; d = np.sqrt((a * a).sum() * (b * b).sum())
            S[i, j] = 0 if d == 0 else (a * b).sum() / d
    return S

def predict_item(R, S, u, i, k):
    M = ~np.isnan(R); umean = np.nanmean(R[u]) if M[u].any() else np.nanmean(R)
    rated = sorted([j for j in range(R.shape[1]) if M[u, j] and S[i, j] > 0], key=lambda j: -S[i, j])[:k]
    if not rated: return umean
    s = np.array([S[i, j] for j in rated]); return np.clip((s * np.array([R[u, j] for j in rated])).sum() / s.sum(), 1, 5)

def als(R, kf, lam, iters=25, seed=0):
    rng = np.random.default_rng(seed); nu, ni = R.shape; M = ~np.isnan(R); g = np.nanmean(R)
    P = rng.normal(0, .1, (nu, kf)); Q = rng.normal(0, .1, (ni, kf)); Rm = np.nan_to_num(R - g)
    for _ in range(iters):
        for u in range(nu):
            j = M[u]
            if j.any(): P[u] = np.linalg.solve(Q[j].T @ Q[j] + lam * np.eye(kf), Q[j].T @ Rm[u, j])
        for i in range(ni):
            j = M[:, i]
            if j.any(): Q[i] = np.linalg.solve(P[j].T @ P[j] + lam * np.eye(kf), P[j].T @ Rm[j, i])
    return g, P, Q

def rmse_pairs(pairs, f, true):
    return float(np.sqrt(np.mean([(f(u, i) - true[u, i]) ** 2 for u, i in pairs])))
