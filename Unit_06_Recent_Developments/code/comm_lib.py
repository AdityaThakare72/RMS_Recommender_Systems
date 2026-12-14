"""Helper functions for the Unit 6 lab (communities, tagging, trust and groups in one small synthetic world).

The world has 160 people in 4 taste communities and 100 films in 4 topics. People rate films, tag films,
befriend each other (mostly inside their community), trust each other, and search the web. Ten fake
accounts (shills) try to push one film. True ratings for every person and film are kept so we can score choices.
"""
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

N_U, N_I, K = 160, 100, 4
TOPICS = ["space", "crime", "romance", "history"]
WORDS = {0: ["scifi", "space", "aliens", "future"], 1: ["crime", "heist", "noir", "detective"],
         2: ["romance", "wedding", "love", "romcom"], 3: ["history", "war", "epic", "period"]}
SYN = {"scifi": "sci-fi", "romcom": "rom-com", "noir": "film-noir", "love": "lovestory"}

def make_world(seed=5):
    rng = np.random.default_rng(seed)
    comm = np.repeat(np.arange(K), N_U // K); topic = np.repeat(np.arange(K), N_I // K)
    base = np.where(comm[:, None] == topic[None, :], 4.3, 2.4)
    base[:, np.arange(N_I) % 5 == 0] = 3.9                      # every fifth film is a crowd-pleaser for all communities
    true = base + rng.normal(0, 0.5, (N_U, N_I))
    true = np.clip(np.round(true), 1, 5)
    seen = rng.random((N_U, N_I)) < 0.12
    R = np.where(seen, true, np.nan)
    G = nx.Graph(); G.add_nodes_from(range(N_U))
    for a in range(N_U):
        for b in range(a + 1, N_U):
            if rng.random() < (0.16 if comm[a] == comm[b] else 0.012): G.add_edge(a, b)
    T = nx.DiGraph(); T.add_nodes_from(range(N_U))
    for a in range(N_U):
        for b in range(N_U):
            if a != b and rng.random() < (0.05 if comm[a] == comm[b] else 0.004): T.add_edge(a, b)
    rows = []
    for u, i in zip(*np.where(seen)):
        w = WORDS[topic[i]]
        for t in rng.choice(w, size=rng.integers(1, 3), replace=False):
            r = rng.random()
            tag = SYN.get(t, t) if r < 0.25 and t in SYN else t
            if r > 0.80: tag = rng.choice(["toread", "favorite", "good", "seen"])   # personal tags say nothing about content
            rows.append((u, i, tag))
    tags = pd.DataFrame(rows, columns=["user", "item", "tag"])
    return dict(comm=comm, topic=topic, true=true, R=R, social=G, trust=T, tags=tags)

def detect(G, true_comm):
    parts = nx.community.greedy_modularity_communities(G)
    lab = np.zeros(len(true_comm), int)
    for c, nodes in enumerate(parts): lab[list(nodes)] = c
    pur = sum(np.bincount(true_comm[lab == c]).max() for c in range(len(parts))) / len(true_comm)
    return lab, len(parts), pur

def search_log(w, n_per=12, seed=1):
    """Each person searches an ambiguous word. Meanings are the 4 topics; the engine shows the global favourite first."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(N_U):
        for q in range(6):
            sense = w["comm"][u] if rng.random() < 0.85 else rng.integers(K)
            rows.append((u, q, sense))
    return pd.DataFrame(rows, columns=["user", "query", "clicked"])

def rank1_hits(log, group_of, test_frac=0.3, seed=2):
    """Share of searches where the top result matches the click: global order vs order learned from the group's own clicks."""
    rng = np.random.default_rng(seed)
    msk = rng.random(len(log)) < test_frac
    tr, te = log[~msk], log[msk]
    glob = tr.groupby("query").clicked.agg(lambda s: s.value_counts().idxmax())
    g = pd.Series(group_of[te.user.values], index=te.index); gtr = pd.Series(group_of[tr.user.values], index=tr.index)
    best = tr.assign(g=gtr).groupby(["g", "query"]).clicked.agg(lambda s: s.value_counts().idxmax())
    h_glob = (te["query"].map(glob) == te.clicked).mean()
    h_comm = np.mean([best.get((gg, q), -1) == c for gg, q, c in zip(g, te["query"], te.clicked)])
    return h_glob, h_comm

def tag_matrix(tags, clean=False):
    t = tags.copy()
    if clean:
        back = {v: k for k, v in SYN.items()}
        t["tag"] = t.tag.replace(back); t = t[~t.tag.isin(["toread", "favorite", "good", "seen"])]
    docs = t.groupby("item").tag.apply(lambda s: " ".join(s)).reindex(range(N_I), fill_value="")
    vec = TfidfVectorizer(token_pattern=r"[^ ]+", sublinear_tf=True)
    return vec, vec.fit_transform(docs), docs

def tag_recs(X, R, train_mask, u, k=10):
    liked = np.where(train_mask[u] & (R[u] >= 4))[0]
    if len(liked) == 0: return []
    prof = np.asarray(X[liked].mean(axis=0)).ravel()
    s = X @ prof; s[np.where(train_mask[u])[0]] = -1
    return list(np.argsort(-s)[:k])

def tag_precision(w, clean, k=10, seed=0):
    rng = np.random.default_rng(seed)
    R = w["R"]; seen = ~np.isnan(R)
    hold = seen & (rng.random(R.shape) < 0.3); tr = seen & ~hold
    Rtr = np.where(tr, R, np.nan)
    _, X, _ = tag_matrix(w["tags"][~hold[w["tags"].user, w["tags"].item]], clean)
    p = []
    for u in range(N_U):
        rec = tag_recs(X, Rtr, tr, u, k)
        if rec: p.append(np.mean([w["true"][u, i] >= 4 for i in rec]))
    return float(np.mean(p))

def cf_predict(R, W, u, i):
    """Weighted average of neighbours' deviations from their own mean, using weights W[u]."""
    mu = np.nanmean(R, axis=1)
    raters = ~np.isnan(R[:, i]); wt = W[u] * raters; wt[u] = 0
    if wt.sum() <= 0: return np.nan
    return mu[u] + (wt * (R[:, i] - mu))[raters].sum() / wt.sum()

def cos_weights(R):
    Z = np.nan_to_num(R - np.nanmean(R, axis=1, keepdims=True)); n = np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    return np.clip(Z @ Z.T / (n * n.T), 0, None)

def trust_weights(T, hops=1, decay=0.6):
    A = nx.to_numpy_array(T, nodelist=range(N_U)); W = A.copy(); P = A.copy()
    for h in range(2, hops + 1):
        P = (P @ A > 0).astype(float); W = np.maximum(W, P * decay ** (h - 1))
    return W

def add_shills(w, target=61, n=10, seed=4):
    """Ten fake accounts copy the average taste a little, then rate the target film 5. They get no trust edges from honest people."""
    rng = np.random.default_rng(seed)
    R = np.vstack([w["R"], np.where(rng.random((n, N_I)) < 0.5, rng.integers(1, 6, (n, N_I)), np.nan)])
    R[-n:, target] = 5.0
    return R

def rmse_cov(R, W, test):
    errs, n = [], 0
    for u, i, r in test:
        p = cf_predict(R, W, u, i)
        if not np.isnan(p): errs.append((np.clip(p, 1, 5) - r) ** 2)
    return float(np.sqrt(np.mean(errs))), len(errs) / len(test)

def split_test(R, frac=0.2, seed=0):
    rng = np.random.default_rng(seed); seen = np.argwhere(~np.isnan(R))
    pick = rng.random(len(seen)) < frac
    test = [(u, i, R[u, i]) for (u, i) in seen[pick]]
    Rtr = R.copy()
    for u, i, _ in test: Rtr[u, i] = np.nan
    return Rtr, test

def group_scores(P, members):
    """P is a person x film table of predicted ratings. Returns one score per film for each aggregation rule."""
    M = P[members]
    ranks = M.argsort(axis=1).argsort(axis=1)
    return {"average": M.mean(0), "least misery": M.min(0), "most pleasure": M.max(0),
            "multiplicative": M.prod(0), "borda": ranks.sum(0), "approval": (M >= 4).sum(0) + 0.001 * M.mean(0)}

def predict_all(R, power=4):
    """Predicted rating for every person and film: neighbours' deviations, weighted by (cosine similarity) to a power."""
    mu = np.nanmean(R, axis=1, keepdims=True); mask = ~np.isnan(R)
    W = cos_weights(R) ** power; np.fill_diagonal(W, 0)
    num = W @ np.nan_to_num(R - mu); den = W @ mask + 1e-9
    return np.clip(mu + num / den, 1, 5)

def group_eval(w, P, size=4, n_groups=300, seed=7, mixed=True):
    rng = np.random.default_rng(seed); comm = w["comm"]; out = {}
    for _ in range(n_groups):
        if mixed: members = [rng.choice(np.where(comm == c)[0]) for c in rng.choice(K, size, replace=size > K)]
        else: members = list(rng.choice(N_U, size, replace=False))
        for name, s in group_scores(P, members).items():
            pick = int(np.argmax(s)); sat = w["true"][members, pick]
            out.setdefault(name, []).append((sat.mean(), sat.min()))
    return pd.DataFrame({k: np.mean(v, axis=0) for k, v in out.items()}, index=["mean satisfaction", "worst-off member"]).T.round(2)

def tag_neighbor_purity(w, frac, clean, k=5, seed=0):
    """Share of each film's 5 nearest films (by tag similarity) that belong to its own topic, plus how many films have any tag."""
    from sklearn.metrics.pairwise import cosine_similarity
    _, X, _ = tag_matrix(w["tags"].sample(frac=frac, random_state=seed), clean)
    S = cosine_similarity(X); np.fill_diagonal(S, -1)
    has = np.asarray(X.sum(axis=1)).ravel() > 0
    ok = [np.mean(w["topic"][np.argsort(-S[i])[:k]] == w["topic"][i]) for i in range(N_I) if has[i]]
    return round(float(np.mean(ok)), 3), int(has.sum())

def shill_shift(w, target=61, n=10, honest=range(40), hops=2):
    """Average predicted rating of the target film for honest users, with cosine weights and with trust weights."""
    R = add_shills(w, target, n) if n else w["R"]
    Wc = cos_weights(R); Wt = np.pad(trust_weights(w["trust"], hops), ((0, n), (0, n)))
    f = lambda W: float(np.nanmean([cf_predict(R, W, u, target) for u in honest]))
    return round(f(Wc), 2), round(f(Wt), 2)
