"""Helper functions for the Unit 5 lab (evaluating recommenders on a small synthetic rating world).

The world has 200 users, 100 films in 5 genres and star ratings from 1 to 5. Two real-life
problems are built in: popular films are rated far more often than rare ones, and people rate
films they like more often than films they dislike (so missing ratings are not random). Film
quality also drifts over time, which makes a random split look easier than a time split.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

N_USERS, N_ITEMS, GENRES = 200, 100, ["action", "comedy", "drama", "scifi", "romance"]

def make_ratings(seed=3):
    rng = np.random.default_rng(seed)
    genre = np.array([GENRES[i % 5] for i in range(N_ITEMS)])
    bu = rng.normal(0, 0.4, N_USERS); bi = rng.normal(0, 0.5, N_ITEMS); drift = rng.normal(0, 1.8, N_ITEMS)
    P = rng.normal(0, 0.7, (N_USERS, 3)); Q = rng.normal(0, 0.7, (N_ITEMS, 3))
    pop = 1.0 / (1 + np.arange(N_ITEMS)) ** 0.8; pop = pop[rng.permutation(N_ITEMS)]; pop /= pop.max()
    rows = []
    for u in range(N_USERS):
        for j in range(N_ITEMS):
            t = rng.random()
            true = 3.4 + bu[u] + bi[j] + drift[j] * (t - 0.5) + P[u] @ Q[j]
            r = int(np.clip(np.round(true + rng.normal(0, 0.5)), 1, 5))
            seen = rng.random() < 0.06 + 1.5 * pop[j] * (0.55 + 0.1 * r)   # popular and liked films get rated more
            if seen: rows.append(dict(user=u, item=j, rating=r, t=t))
    df = pd.DataFrame(rows)
    return df, pd.DataFrame(dict(item=range(N_ITEMS), genre=genre))

def split_random(df, test_frac=0.2, seed=0):
    te = df.sample(frac=test_frac, random_state=seed)
    return df.drop(te.index), te

def split_time(df, test_frac=0.2):
    cut = df.t.quantile(1 - test_frac)
    return df[df.t < cut], df[df.t >= cut]

def to_matrix(df):
    M = np.full((N_USERS, N_ITEMS), np.nan)
    M[df.user.values, df.item.values] = df.rating.values
    return M

def fit_predict(train, k=3, shrink=5.0):
    """Biased baseline plus a rank-k SVD of the residuals. Returns a full users x items prediction matrix."""
    M = to_matrix(train); mu = np.nanmean(M)
    cnt_i = (~np.isnan(M)).sum(0); cnt_u = (~np.isnan(M)).sum(1)
    bi = np.nansum(M - mu, 0) / (cnt_i + shrink)
    bu = np.nansum(M - mu - bi, 1) / (cnt_u + shrink)
    R = np.nan_to_num(M - mu - bi[None, :] - bu[:, None])
    low = TruncatedSVD(k, random_state=0)
    L = low.inverse_transform(low.fit_transform(R)) if k > 0 else 0
    return np.clip(mu + bi[None, :] + bu[:, None] + L, 1, 5)

def mean_pred(train):
    return np.full((N_USERS, N_ITEMS), train.rating.mean())

def item_mean_pred(train, shrink=5.0):
    mu = train.rating.mean(); g = train.groupby("item").rating.agg(["sum", "count"])
    bi = ((g["sum"] - mu * g["count"]) / (g["count"] + shrink)).reindex(range(N_ITEMS)).fillna(0).values
    return np.tile(np.clip(mu + bi, 1, 5), (N_USERS, 1))

def pop_scores(train):
    c = train.groupby("item").size().reindex(range(N_ITEMS)).fillna(0).values
    return np.tile(c, (N_USERS, 1)).astype(float)

def rmse(test, P):
    e = test.rating.values - P[test.user.values, test.item.values]; return float(np.sqrt(np.mean(e ** 2)))

def mae(test, P):
    e = test.rating.values - P[test.user.values, test.item.values]; return float(np.mean(np.abs(e)))

def topn(train, S, k=10):
    """Top-k items per user among items not in train."""
    S = S.copy().astype(float); S[train.user.values, train.item.values] = -np.inf
    return np.argsort(-S, axis=1, kind="stable")[:, :k]

def rank_metrics(test, top, k=10, rel=4):
    """precision@k, recall@k, hit rate and NDCG@k with relevant = test rating >= rel."""
    P, R, H, N = [], [], [], []
    for u, g in test.groupby("user"):
        relset = set(g[g.rating >= rel].item)
        if not relset: continue
        lst = top[u, :k]; hit = np.array([i in relset for i in lst], float)
        P.append(hit.mean()); R.append(hit.sum() / len(relset)); H.append(float(hit.sum() > 0))
        dcg = (hit / np.log2(np.arange(2, k + 2))).sum()
        ideal = (1 / np.log2(np.arange(2, min(len(relset), k) + 2))).sum()
        N.append(dcg / ideal)
    return dict(precision=np.mean(P), recall=np.mean(R), hit=np.mean(H), ndcg=np.mean(N), users=len(P))

def coverage(top):
    return len(set(top.ravel())) / N_ITEMS

def diversity(top, genres):
    g = genres.genre.values; out = []
    for lst in top:
        gg = g[lst]; n = len(gg)
        out.append(np.mean([gg[a] != gg[b] for a in range(n) for b in range(a + 1, n)]))
    return float(np.mean(out))

def novelty(top, train):
    p = train.groupby("item").size().reindex(range(N_ITEMS)).fillna(0).values / train.user.nunique()
    return float(np.mean(-np.log2(np.clip(p[top], 1e-3, 1))))

def mmr_rerank(train, S, genres, lam=0.7, k=10, pool=30):
    """Greedy re-ranking: score minus a penalty for every already chosen item of the same genre."""
    base = topn(train, S, pool); g = genres.genre.values; out = []
    z = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)
    for u in range(N_USERS):
        cand, chosen = list(base[u]), []
        while len(chosen) < k:
            sc = [lam * z[u, c] - (1 - lam) * sum(g[c] == g[x] for x in chosen) for c in cand]
            best = cand[int(np.argmax(sc))]; chosen.append(best); cand.remove(best)
        out.append(chosen)
    return np.array(out)
