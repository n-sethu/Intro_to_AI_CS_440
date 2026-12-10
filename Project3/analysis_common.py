"""Shared helpers for the policy comparison and extension analyses.

Everything here is written with NumPy only (no scikit-learn / SciPy), per the
project's "implement the core algorithms directly" requirement:
episode loading and pairing, paired-difference statistics, bootstrap,
grouped cross-validation, L2 logistic regression, a small MLP, PCA and ROC AUC.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np

BASELINE = "BaselineTypeBBot"
IMPROVED = "ImprovedTypeBBot"
POLICIES = (BASELINE, IMPROVED)


# --------------------------------------------------------------------------
# Episode files
# --------------------------------------------------------------------------

def episode_paths(episode_dir):
    paths = sorted(Path(episode_dir).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no .npz episodes in {episode_dir}")
    return paths


def episode_key(meta):
    """Episodes are paired by (generator seed, grid size, scenario id)."""
    return int(meta["seed"]), int(meta["grid_size"]), int(meta["scenario_id"])


def load_episode(path, keys=None):
    """Load one episode .npz. `keys` limits which arrays are decompressed."""
    with np.load(path, allow_pickle=False) as data:
        names = data.files if keys is None else [k for k in keys if k in data.files]
        out = {k: data[k] for k in names}
    for k in ("policy", "status", "error"):
        if k in out:
            out[k] = str(out[k])
    for k in ("found",):
        if k in out:
            out[k] = bool(out[k])
    out["path"] = str(path)
    return out


META_KEYS = ("policy", "status", "found", "scenario_id", "seed", "grid_size",
             "move_counts", "scan_counts", "layout_seed", "bot_seed")


def load_metadata(episode_dir):
    """Light-weight per-episode summary (no state tensors)."""
    rows = []
    for path in episode_paths(episode_dir):
        ep = load_episode(path, META_KEYS)
        rows.append(dict(
            path=str(path), policy=ep["policy"], status=ep["status"], found=ep["found"],
            key=episode_key(ep), moves=int(ep["move_counts"][-1]),
            scans=int(ep["scan_counts"][-1]), rounds=len(ep["move_counts"]) - 1,
        ))
    return rows


def pair_episodes(rows):
    """Return {key: {policy: row}} restricted to keys that have both policies."""
    by_key = defaultdict(dict)
    for r in rows:
        if r["policy"] in by_key[r["key"]]:
            raise ValueError(f"duplicate episode for {r['key']} {r['policy']}")
        by_key[r["key"]][r["policy"]] = r
    return {k: v for k, v in sorted(by_key.items()) if all(p in v for p in POLICIES)}


def scenario_split(keys, test_fraction=0.2, seed=0):
    """Deterministic train/test split of scenario keys (whole scenarios only)."""
    keys = sorted(set(keys))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))
    n_test = max(1, int(round(test_fraction * len(keys))))
    test = {keys[i] for i in order[:n_test]}
    return [k for k in keys if k not in test], sorted(test)


# --------------------------------------------------------------------------
# Paired statistics
# --------------------------------------------------------------------------

def _normal_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def _t_sf(t, df):
    """Survival function of Student's t via the regularized incomplete beta
    function (continued fraction, Numerical Recipes 6.4)."""
    x = df / (df + t * t)
    a, b = df / 2.0, 0.5

    def betacf(a, b, x, iters=300, eps=1e-14):
        qab, qap, qam = a + b, a + 1, a - 1
        c, d = 1.0, 1 - qab * x / qap
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        h = d
        for m in range(1, iters + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1 + aa / c if abs(c) > 1e-300 else 1e300
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1 + aa / c if abs(c) > 1e-300 else 1e300
            delta = d * c
            h *= delta
            if abs(delta - 1) < eps:
                break
        return h

    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1 - x)) if 0 < x < 1 else 0.0
    if x < (a + 1) / (a + b + 2):
        ib = front * betacf(a, b, x) / a
    else:
        ib = 1 - front * betacf(b, a, 1 - x) / b
    half = 0.5 * ib  # P(T > |t|)
    return half if t >= 0 else 1 - half


def paired_t_test(d):
    d = np.asarray(d, float)
    n = d.size
    sd = d.std(ddof=1)
    if n < 2 or sd == 0:
        return dict(t=float("nan"), df=n - 1, p=float("nan"))
    t = d.mean() / (sd / math.sqrt(n))
    return dict(t=float(t), df=n - 1, p=float(min(1.0, 2 * _t_sf(abs(t), n - 1))))


def wilcoxon_signed_rank(d):
    """Two-sided Wilcoxon signed-rank test (zeros dropped, average ranks for
    ties, normal approximation with tie correction and continuity correction)."""
    d = np.asarray(d, float)
    d = d[d != 0]
    n = d.size
    if n == 0:
        return dict(W_plus=0.0, n_nonzero=0, z=float("nan"), p=float("nan"))
    ranks = average_ranks(np.abs(d))
    w_plus = ranks[d > 0].sum()
    mean = n * (n + 1) / 4
    _, counts = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - (counts ** 3 - counts).sum() / 48
    z = (w_plus - mean - 0.5 * np.sign(w_plus - mean)) / math.sqrt(var)
    return dict(W_plus=float(w_plus), n_nonzero=int(n), z=float(z),
                p=float(min(1.0, 2 * _normal_sf(abs(z)))))


def average_ranks(x):
    x = np.asarray(x)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size)
    sx = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def sign_flip_test(d, n_perm=100_000, seed=0):
    """Two-sided paired permutation test of mean(d) = 0 (random sign flips)."""
    d = np.asarray(d, float)
    n = d.size
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    if n <= 16:  # exact enumeration
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        stats = np.abs((signs * d).mean(axis=1))
        return float((stats >= obs - 1e-12).mean())
    hits, done, chunk = 0, 0, 10_000
    while done < n_perm:
        m = min(chunk, n_perm - done)
        signs = rng.integers(0, 2, size=(m, n)) * 2 - 1
        hits += int((np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).sum())
        done += m
    return float((hits + 1) / (n_perm + 1))


def bootstrap_ci(x, stat=np.mean, n_boot=10_000, level=0.95, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    vals = np.array([stat(x[i]) for i in idx]) if stat is not np.mean else x[idx].mean(axis=1)
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def summarize_paired(d, seed=0):
    """Full summary for a vector of paired differences."""
    d = np.asarray(d, float)
    out = dict(
        n=int(d.size), mean=float(d.mean()), sd=float(d.std(ddof=1)) if d.size > 1 else float("nan"),
        median=float(np.median(d)),
        mean_ci95=bootstrap_ci(d, seed=seed),
        median_ci95=bootstrap_ci(d, stat=np.median, n_boot=4000, seed=seed),
        frac_positive=float((d > 0).mean()), frac_negative=float((d < 0).mean()),
        frac_zero=float((d == 0).mean()),
        t_test=paired_t_test(d), wilcoxon=wilcoxon_signed_rank(d),
        sign_flip_p=sign_flip_test(d, seed=seed),
    )
    sd = out["sd"]
    out["cohens_dz"] = float(out["mean"] / sd) if sd and sd > 0 else float("nan")
    return out


# --------------------------------------------------------------------------
# Learning: standardization, logistic regression, MLP, PCA, metrics
# --------------------------------------------------------------------------

class Standardizer:
    def fit(self, X):
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-12] = 1.0
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))  # numerically stable


class LogisticRegression:
    """L2-regularized logistic regression fit by Newton's method (IRLS).
    Loss = mean log-loss + lam/2 * ||w||^2 (intercept not penalized).
    Inputs are standardized internally so coefficients are comparable."""

    def __init__(self, lam=1e-3, max_iter=100, tol=1e-8):
        self.lam, self.max_iter, self.tol = lam, max_iter, tol

    def fit(self, X, y, sample_weight=None):
        self.scaler = Standardizer().fit(X)
        Z = np.hstack([np.ones((X.shape[0], 1)), self.scaler.transform(X)])
        n, k = Z.shape
        sw = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
        sw = sw / sw.mean()
        reg = self.lam * np.eye(k); reg[0, 0] = 0.0
        w = np.zeros(k)
        for _ in range(self.max_iter):
            p = sigmoid(Z @ w)
            grad = Z.T @ (sw * (p - y)) / n + reg @ w
            H = (Z * (sw * p * (1 - p))[:, None]).T @ Z / n + reg + 1e-10 * np.eye(k)
            step = np.linalg.solve(H, grad)
            w -= step
            if np.abs(step).max() < self.tol:
                break
        self.w = w
        return self

    def decision_function(self, X):
        return self.w[0] + self.scaler.transform(X) @ self.w[1:]

    def predict_proba(self, X):
        return sigmoid(self.decision_function(X))

    @property
    def coef_standardized(self):
        return self.w[1:]


class MLPClassifier:
    """One-hidden-layer ReLU network trained with full-batch Adam on log-loss.
    Used only as a nonlinear check on the linear model."""

    def __init__(self, hidden=32, lam=1e-4, epochs=400, lr=1e-2, seed=0):
        self.hidden, self.lam, self.epochs, self.lr, self.seed = hidden, lam, epochs, lr, seed

    def fit(self, X, y, sample_weight=None):
        rng = np.random.default_rng(self.seed)
        self.scaler = Standardizer().fit(X)
        Z = self.scaler.transform(X)
        n, k = Z.shape
        sw = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
        sw = sw / sw.mean()
        params = [rng.normal(0, math.sqrt(2 / k), (k, self.hidden)), np.zeros(self.hidden),
                  rng.normal(0, math.sqrt(1 / self.hidden), self.hidden), np.zeros(1)]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2 = 0.9, 0.999
        for t in range(1, self.epochs + 1):
            W1, c1, w2, c2 = params
            h_pre = Z @ W1 + c1
            h = np.maximum(h_pre, 0)
            p = sigmoid(h @ w2 + c2)
            g_out = sw * (p - y) / n
            grads = [None, None, h.T @ g_out + self.lam * w2, np.array([g_out.sum()])]
            g_h = np.outer(g_out, w2) * (h_pre > 0)
            grads[0] = Z.T @ g_h + self.lam * W1
            grads[1] = g_h.sum(axis=0)
            for i, g in enumerate(grads):
                m[i] = b1 * m[i] + (1 - b1) * g
                v[i] = b2 * v[i] + (1 - b2) * g * g
                params[i] -= self.lr * (m[i] / (1 - b1 ** t)) / (np.sqrt(v[i] / (1 - b2 ** t)) + 1e-8)
        self.params = params
        return self

    def predict_proba(self, X):
        W1, c1, w2, c2 = self.params
        h = np.maximum(self.scaler.transform(X) @ W1 + c1, 0)
        return sigmoid(h @ w2 + c2)


class PCA:
    """PCA by SVD of the centered data matrix."""

    def __init__(self, n_components):
        self.k = n_components

    def fit(self, X):
        self.mean = X.mean(axis=0)
        _, s, vt = np.linalg.svd(X - self.mean, full_matrices=False)
        var = s ** 2 / max(1, X.shape[0] - 1)
        self.components = vt[: self.k]
        self.explained_variance_ratio = var[: self.k] / var.sum()
        return self

    def transform(self, X):
        return (X - self.mean) @ self.components.T


def roc_auc(y, score):
    """AUC = P(score_pos > score_neg) with ties counted 1/2 (Mann-Whitney)."""
    y = np.asarray(y).astype(bool)
    r = average_ranks(np.asarray(score, float))
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def log_loss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def group_kfold(groups, k=5, seed=0):
    """Yield (train_idx, test_idx) with every group entirely in one fold."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(uniq, rng.permutation(uniq.size) % k))
    fold = np.array([fold_of[g] for g in groups])
    for f in range(k):
        yield np.flatnonzero(fold != f), np.flatnonzero(fold == f)


def ridge_fit(X, y, lam=1.0):
    """Closed-form ridge regression (intercept unpenalized) on standardized X."""
    sc = Standardizer().fit(X)
    Z = np.hstack([np.ones((X.shape[0], 1)), sc.transform(X)])
    reg = lam * np.eye(Z.shape[1]); reg[0, 0] = 0
    w = np.linalg.solve(Z.T @ Z + reg, Z.T @ y)
    return sc, w
