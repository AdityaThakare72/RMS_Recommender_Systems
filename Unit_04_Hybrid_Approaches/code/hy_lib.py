"""Helper functions for the Unit 4 lab (hybrid recommenders on a small synthetic world).

The world has 80 films with text, 100 users with favourite genres, and one hidden quality
score per film that is NOT in the text. Collaborative signals can learn quality, content
signals can learn genre, and neither alone sees both. Films 70 to 79 are cold: nobody
has rated them in the training data.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
import cb_lib

N_ITEMS, N_USERS, N_COLD = 80, 100, 10
GENRE_W, QUAL_W = 3.0, 1.2

def make_world(seed=5, n_train=20, n_test=10):
    rng = np.random.default_rng(seed)
    cat = cb_lib.make_catalogue(seed=7, n_items=N_ITEMS)
    quality = rng.normal(0, 1, N_ITEMS)                  # hidden: not visible in the text
    pw = 1.0 / (1 + np.arange(N_ITEMS - N_COLD)) ** 0.9; pw /= pw.sum()   # a few films are rated a lot, most rarely
    pw = pw[rng.permutation(len(pw))]
    rows = []
    for u in range(N_USERS):
        favs = list(rng.choice(cb_lib.GENRES, rng.choice([1, 2]), replace=False))
        warm = rng.choice(N_ITEMS - N_COLD, n_train, replace=False, p=pw)
        rest = np.setdiff1d(np.arange(N_ITEMS), warm)
        test = np.concatenate([rng.choice(rest[rest >= N_ITEMS - N_COLD], 3, replace=False),
                               rng.choice(rest[rest < N_ITEMS - N_COLD], n_test - 3, replace=False)])
        for split, idx in (("train", warm), ("test", test)):
            for j in idx:
                z = -0.5 + GENRE_W * (cat.genre[j] in favs) + QUAL_W * quality[j]
                rows.append(dict(user=u, j=int(j), liked=int(rng.random() < 1 / (1 + np.exp(-z))), split=split))
    return cat, pd.DataFrame(rows)

def like_matrix(ev):
    """Users x items matrix: +1 liked, -1 disliked, 0 not rated (training rows only)."""
    M = np.zeros((N_USERS, N_ITEMS))
    tr = ev[ev.split == "train"]
    M[tr.user.values, tr.j.values] = np.where(tr.liked.values == 1, 1.0, -1.0)
    return M

def cos_rows(A):
    n = np.linalg.norm(A, axis=1, keepdims=True); n[n == 0] = 1
    A = A / n
    return A @ A.T

def cf_scores(M):
    """Item-based CF: score(u, j) = sum over rated i of sim(i, j) * rating(u, i). Cold items score 0."""
    S = cos_rows(M.T); np.fill_diagonal(S, 0)
    return M @ S

def cb_scores(cat, M, beta=0.25):
    """Content profile: mean liked vector minus beta times mean disliked vector, cosine to every film."""
    X = TfidfVectorizer().fit_transform(cat.text).toarray()
    out = np.zeros((N_USERS, N_ITEMS))
    for u in range(N_USERS):
        pos, neg = M[u] > 0, M[u] < 0
        p = X[pos].mean(0) if pos.any() else np.zeros(X.shape[1])
        if neg.any(): p = p - beta * X[neg].mean(0)
        out[u] = X @ p
    return out

def zrow(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)

def auc_of(ev, S):
    """Mean per-user AUC of scores S[u, j] on the held-out films."""
    a = []
    for u, g in ev[ev.split == "test"].groupby("user"):
        if g.liked.nunique() < 2: continue
        a.append(roc_auc_score(g.liked, S[u, g.j.values]))
    return float(np.mean(a)), len(a)

def auc_cold(ev, S, cold=True):
    """Pooled AUC on cold (or warm) held-out films only, per user then averaged."""
    t = ev[(ev.split == "test") & ((ev.j >= N_ITEMS - N_COLD) == cold)]
    a = []
    for u, g in t.groupby("user"):
        if g.liked.nunique() < 2: continue
        a.append(roc_auc_score(g.liked, S[u, g.j.values]))
    return float(np.mean(a)), len(a)

# ---------------- hybrid designs ----------------
def weighted(cf, cb, alpha):
    """Parallel: alpha times z-scored CF plus (1 - alpha) times z-scored content score."""
    return alpha * zrow(cf) + (1 - alpha) * zrow(cb)

def switching(cf, cb, M, min_ratings):
    """Parallel: use CF for films with at least min_ratings training ratings, else content. Scores are z-scored first."""
    n_rated = (M != 0).sum(0)
    use_cf = (n_rated >= min_ratings)[None, :]
    return np.where(use_cf, zrow(cf), zrow(cb))

def mixed(cf, cb, ev, k=5):
    """Parallel: interleave the two ranked lists (CF first, then content, and so on), skipping duplicates."""
    S = np.zeros_like(cf)
    for u, g in ev[ev.split == "test"].groupby("user"):
        js = g.j.values
        a = list(js[np.argsort(-cf[u, js], kind="stable")]); b = list(js[np.argsort(-cb[u, js], kind="stable")])
        order = []
        for x, y in zip(a, b):
            for z in (x, y):
                if z not in order: order.append(z)
        for pos, z in enumerate(order): S[u, z] = len(order) - pos
    return S

def cascade(cf, cb, bins=3):
    """Pipeline: CF puts films into coarse buckets, content breaks ties inside each bucket."""
    out = np.zeros_like(cf)
    z = zrow(cf)
    edges = np.quantile(z, np.linspace(0, 1, bins + 1)[1:-1])
    bucket = np.digitize(z, edges)
    return bucket * 1000 + zrow(cb)

def augmented_cf(cat, M, w=0.5, beta=0.25):
    """Feature augmentation: fill empty cells with content-based guesses (scaled by w), then run item CF."""
    cb = cb_scores(cat, M, beta)
    guess = zrow(cb) * w
    A = np.where(M != 0, M, guess)
    S = cos_rows(A.T); np.fill_diagonal(S, 0)
    return A @ S

def meta_level(cat, M, beta=0.25):
    """Meta-level: content profiles become the user description; neighbours are found from profiles, not ratings."""
    X = TfidfVectorizer().fit_transform(cat.text).toarray()
    P = np.zeros((N_USERS, X.shape[1]))
    for u in range(N_USERS):
        pos, neg = M[u] > 0, M[u] < 0
        if pos.any(): P[u] += X[pos].mean(0)
        if neg.any(): P[u] -= beta * X[neg].mean(0)
    U = cos_rows(P); np.fill_diagonal(U, 0)
    U = np.clip(U, 0, None)
    num = U @ M
    den = U @ (M != 0) + 1e-9
    return num / den

def feature_combo(cat, ev, M, n_factors=10, C=1.0):
    """Monolithic: one logistic model per user on [TF-IDF words + collaborative factors of each film]."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.decomposition import TruncatedSVD
    X = TfidfVectorizer().fit_transform(cat.text).toarray()
    F = TruncatedSVD(n_factors, random_state=0).fit_transform(M.T)
    F = F / (np.abs(F).max(0) + 1e-9)
    Z = np.hstack([X, F])
    S = np.zeros((N_USERS, N_ITEMS))
    tr = ev[ev.split == "train"]
    for u, g in tr.groupby("user"):
        if g.liked.nunique() < 2: continue
        m = LogisticRegression(C=C, max_iter=500).fit(Z[g.j.values], g.liked.values)
        S[u] = m.decision_function(Z)
    return S
