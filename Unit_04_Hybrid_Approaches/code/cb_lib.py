"""Helper functions for Unit 3 lab (content-based recommendation on a small synthetic catalogue).

Every function is short and is opened step by step inside Unit_03_Lab.ipynb.
"""
import numpy as np
import pandas as pd

POOLS = {
    "scifi":   ["space", "rocket", "alien", "planet", "robot", "galaxy", "laser", "future", "orbit", "android", "starship", "quantum"],
    "romance": ["love", "wedding", "kiss", "heart", "romance", "dance", "letter", "passion", "marriage", "date", "flowers", "tender"],
    "crime":   ["murder", "detective", "heist", "police", "gang", "witness", "alibi", "prison", "mafia", "clue", "suspect", "revenge"],
    "comedy":  ["funny", "prank", "party", "joke", "silly", "road", "roommates", "awkward", "mixup", "hilarious", "circus", "slapstick"],
}
GENERIC = ["story", "film", "life", "world", "man", "woman", "city", "night", "family", "friend"]
GENRES = list(POOLS)

def make_catalogue(seed=7, n_items=80):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_items):
        g = GENRES[i % 4]
        sec = rng.choice([x for x in GENRES if x != g]) if rng.random() < 0.3 else None
        words = list(rng.choice(POOLS[g], 6))
        if sec: words += list(rng.choice(POOLS[sec], 2))
        words += list(rng.choice(GENERIC, 4))
        rng.shuffle(words)
        rows.append(dict(item=f"M{i:02d}", genre=g, second=sec, text=" ".join(words)))
    return pd.DataFrame(rows)

def make_users(cat, seed=11, n_users=60, n_rated=24):
    """Each user loves one or two genres. Returns long table user, item index, liked (1/0), split."""
    rng = np.random.default_rng(seed)
    out = []
    for u in range(n_users):
        favs = list(rng.choice(GENRES, rng.choice([1, 2]), replace=False))
        idx = rng.choice(len(cat), n_rated, replace=False)
        for pos, j in enumerate(idx):
            p = 0.88 if cat.genre[j] in favs else 0.12
            out.append(dict(user=u, j=int(j), liked=int(rng.random() < p), split="train" if pos < 14 else "test",
                            favs="+".join(favs)))
    return pd.DataFrame(out)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

def profile_auc(cat, users, vec_kwargs=None, use_dislikes=False, beta=0.25):
    """Mean per-user AUC of ranking held-out items by cosine to the user profile."""
    vec = TfidfVectorizer(**(vec_kwargs or {}))
    X = vec.fit_transform(cat.text)                 # rows are L2 normalised, so dot product is cosine
    aucs = []
    for u, g in users.groupby("user"):
        tr, te = g[g.split == "train"], g[g.split == "test"]
        if te.liked.nunique() < 2 or tr.liked.sum() == 0: continue
        prof = np.asarray(X[tr[tr.liked == 1].j.values].mean(axis=0)).ravel()
        if use_dislikes and (tr.liked == 0).any():
            prof = prof - beta * np.asarray(X[tr[tr.liked == 0].j.values].mean(axis=0)).ravel()
        scores = X[te.j.values] @ prof
        aucs.append(roc_auc_score(te.liked, scores))
    return float(np.mean(aucs)), len(aucs)

from sklearn.metrics import accuracy_score

def classifier_auc(cat, users, make_model, vec_kwargs=None):
    """Fit one small classifier per user on their train items. Returns mean per-user AUC on held-out items."""
    X = TfidfVectorizer(**(vec_kwargs or {})).fit_transform(cat.text)
    aucs = []
    for u, g in users.groupby("user"):
        tr, te = g[g.split == "train"], g[g.split == "test"]
        if tr.liked.nunique() < 2 or te.liked.nunique() < 2: continue
        m = make_model().fit(X[tr.j.values], tr.liked.values)
        s = m.predict_proba(X[te.j.values])[:, 1]
        aucs.append(roc_auc_score(te.liked, s))
    return float(np.mean(aucs)), len(aucs)
