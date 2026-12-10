from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np

BASELINE = "BaselineTypeBBot"
IMPROVED = "ImprovedTypeBBot"
POLICIES = (BASELINE, IMPROVED)


# Episode files

def episode_paths(episode_dir):
    paths = sorted(Path(episode_dir).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no .npz episodes in {episode_dir}")
    return paths


def episode_key(meta):
    return int(meta["seed"]), int(meta["grid_size"]), int(meta["scenario_id"])


def load_episode(path, keys=None):
    # Load only the requested arrays when callers just need metadata.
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
    # Put both policies under one scenario key before dropping incomplete pairs.
    by_key = defaultdict(dict)
    for r in rows:
        if r["policy"] in by_key[r["key"]]:
            raise ValueError(f"duplicate episode for {r['key']} {r['policy']}")
        by_key[r["key"]][r["policy"]] = r
    return {k: v for k, v in sorted(by_key.items()) if all(p in v for p in POLICIES)}


def scenario_split(keys, test_fraction=0.2, seed=0):
    # Split scenario IDs first so both policies and all their snapshots stay together.
    keys = sorted(set(keys))
    rng = np.random.default_rng(seed)
    # Shuffle the whole scenario keys so nearby snapshots stay in one split.
    order = rng.permutation(len(keys))
    n_test = max(1, int(round(test_fraction * len(keys))))
    test = {keys[i] for i in order[:n_test]}
    return [k for k in keys if k not in test], sorted(test)


# Paired statistics

def _normal_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def _t_sf(t, df):
    # Use the incomplete beta continued fraction (Numerical Recipes, 6.4).
    beta_input = df / (df + t * t)
    a, b = df / 2.0, 0.5

    def betacf(a, b, x, iters=300, eps=1e-14):
        sum_shapes, first_shape_plus_one, first_shape_minus_one = a + b, a + 1, a - 1
        numerator_term, reciprocal_term = 1.0, 1 - sum_shapes * x / first_shape_plus_one
        reciprocal_term = 1 / (reciprocal_term if abs(reciprocal_term) > 1e-300 else 1e-300)
        fraction = reciprocal_term
        for iteration in range(1, iters + 1):
            double_iteration = 2 * iteration
            coefficient = iteration * (b - iteration) * x / ((first_shape_minus_one + double_iteration) * (a + double_iteration))
            reciprocal_term = 1 + coefficient * reciprocal_term
            reciprocal_term = 1 / (reciprocal_term if abs(reciprocal_term) > 1e-300 else 1e-300)
            numerator_term = 1 + coefficient / numerator_term if abs(numerator_term) > 1e-300 else 1e300
            fraction *= reciprocal_term * numerator_term
            coefficient = -(a + iteration) * (sum_shapes + iteration) * x / ((a + double_iteration) * (first_shape_plus_one + double_iteration))
            reciprocal_term = 1 + coefficient * reciprocal_term
            reciprocal_term = 1 / (reciprocal_term if abs(reciprocal_term) > 1e-300 else 1e-300)
            numerator_term = 1 + coefficient / numerator_term if abs(numerator_term) > 1e-300 else 1e300
            update = reciprocal_term * numerator_term
            fraction *= update
            if abs(update - 1) < eps:
                break
        return fraction

    log_beta_factor = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    beta_factor = math.exp(log_beta_factor + a * math.log(beta_input) + b * math.log(1 - beta_input)) if 0 < beta_input < 1 else 0.0
    if beta_input < (a + 1) / (a + b + 2):
        incomplete_beta = beta_factor * betacf(a, b, beta_input) / a
    else:
        incomplete_beta = 1 - beta_factor * betacf(b, a, 1 - beta_input) / b
    upper_tail = 0.5 * incomplete_beta  # P(T > |t|)
    return upper_tail if t >= 0 else 1 - upper_tail


def paired_t_test(d):
    differences = d
    differences = np.asarray(differences, float)
    sample_count = differences.size
    standard_deviation = differences.std(ddof=1)
    if sample_count < 2 or standard_deviation == 0:
        return dict(t=float("nan"), df=sample_count - 1, p=float("nan"))
    t_statistic = differences.mean() / (standard_deviation / math.sqrt(sample_count))
    return dict(t=float(t_statistic), df=sample_count - 1, p=float(min(1.0, 2 * _t_sf(abs(t_statistic), sample_count - 1))))


def wilcoxon_signed_rank(d):
    # Drop zero differences and use average ranks for ties.
    differences = d
    differences = np.asarray(differences, float)
    differences = differences[differences != 0]
    sample_count = differences.size
    if sample_count == 0:
        return dict(W_plus=0.0, n_nonzero=0, z=float("nan"), p=float("nan"))
    # Rank the size of each difference, then sum the ranks where it was positive.
    ranks = average_ranks(np.abs(differences))
    w_plus = ranks[differences > 0].sum()
    mean = sample_count * (sample_count + 1) / 4
    _, tie_counts = np.unique(np.abs(differences), return_counts=True)
    rank_variance = sample_count * (sample_count + 1) * (2 * sample_count + 1) / 24 - (tie_counts ** 3 - tie_counts).sum() / 48
    z_score = (w_plus - mean - 0.5 * np.sign(w_plus - mean)) / math.sqrt(rank_variance)
    return dict(W_plus=float(w_plus), n_nonzero=int(sample_count), z=float(z_score),
                p=float(min(1.0, 2 * _normal_sf(abs(z_score)))))


def average_ranks(x):
    values = x
    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size)
    sorted_values = values[order]
    tie_start = 0
    # Find each block of equal values and give every value in it the same rank.
    while tie_start < values.size:
        tie_end = tie_start
        while tie_end + 1 < values.size and sorted_values[tie_end + 1] == sorted_values[tie_start]:
            tie_end += 1
        ranks[order[tie_start:tie_end + 1]] = (tie_start + tie_end) / 2 + 1
        tie_start = tie_end + 1
    return ranks


def sign_flip_test(d, n_perm=100_000, seed=0):
    differences = d
    differences = np.asarray(differences, float)
    sample_count = differences.size
    observed_mean = abs(differences.mean())
    rng = np.random.default_rng(seed)
    # For small samples, try every possible combination of signs.
    if sample_count <= 16:  # exact enumeration
        signs = ((np.arange(2 ** sample_count)[:, None] >> np.arange(sample_count)) & 1) * 2 - 1
        permuted_means = np.abs((signs * differences).mean(axis=1))
        return float((permuted_means >= observed_mean - 1e-12).mean())
    extreme_count, permutations_done, batch_size = 0, 0, 10_000
    # Generate random signs in batches so a large test fits in memory.
    while permutations_done < n_perm:
        current_batch = min(batch_size, n_perm - permutations_done)
        signs = rng.integers(0, 2, size=(current_batch, sample_count)) * 2 - 1
        extreme_count += int((np.abs((signs * differences).mean(axis=1)) >= observed_mean - 1e-12).sum())
        permutations_done += current_batch
    return float((extreme_count + 1) / (n_perm + 1))


def bootstrap_ci(x, stat=np.mean, n_boot=10_000, level=0.95, seed=0):
    values = x
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    # Build each bootstrap sample by drawing rows with replacement.
    sample_indices = rng.integers(0, values.size, size=(n_boot, values.size))
    sample_statistics = np.array([stat(values[indices]) for indices in sample_indices]) if stat is not np.mean else values[sample_indices].mean(axis=1)
    lower_bound, upper_bound = np.quantile(sample_statistics, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lower_bound), float(upper_bound)


def holm(pvalues):
    raw_pvalues = np.asarray(pvalues, float)
    order = np.argsort(raw_pvalues)
    test_count = raw_pvalues.size
    adjusted_pvalues = np.empty(test_count)
    running_maximum = 0.0
    # Adjust the smallest p-values first and keep the adjusted values in order.
    for rank, test_index in enumerate(order):
        running_maximum = max(running_maximum, (test_count - rank) * raw_pvalues[test_index])
        adjusted_pvalues[test_index] = min(1.0, running_maximum)
    return adjusted_pvalues


def summarize_paired(d, seed=0):
    differences = d
    differences = np.asarray(differences, float)
    summary = dict(
        n=int(differences.size), mean=float(differences.mean()), sd=float(differences.std(ddof=1)) if differences.size > 1 else float("nan"),
        median=float(np.median(differences)),
        mean_ci95=bootstrap_ci(differences, seed=seed),
        median_ci95=bootstrap_ci(differences, stat=np.median, n_boot=4000, seed=seed),
        frac_positive=float((differences > 0).mean()), frac_negative=float((differences < 0).mean()),
        frac_zero=float((differences == 0).mean()),
        t_test=paired_t_test(differences), wilcoxon=wilcoxon_signed_rank(differences),
        sign_flip_p=sign_flip_test(differences, seed=seed),
    )
    standard_deviation = summary["sd"]
    summary["cohens_dz"] = float(summary["mean"] / standard_deviation) if standard_deviation and standard_deviation > 0 else float("nan")
    return summary


# Learning: standardization, logistic regression, MLP, PCA, metrics

class Standardizer:
    def fit(self, X):
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        # Constant columns become zero after centering. Use a scale of one for them.
        self.sd[self.sd < 1e-12] = 1.0
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))  # numerically stable


class LogisticRegression:
    # Fit the coefficients with Newton updates on scaled inputs.


    def __init__(self, lam=1e-3, max_iter=100, tol=1e-8):
        self.lam, self.max_iter, self.tol = lam, max_iter, tol

    def fit(self, X, y, sample_weight=None):
        self.scaler = Standardizer().fit(X)
        Z = np.hstack([np.ones((X.shape[0], 1)), self.scaler.transform(X)])
        n, k = Z.shape
        sw = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
        sw = sw / sw.mean()
        reg = self.lam * np.eye(k)
        reg[0, 0] = 0.0
        w = np.zeros(k)
        # Recompute the slope and curvature before each Newton update.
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
    # Use one hidden layer to check for patterns a linear model might miss.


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
        # Run the training batch forward, then work backward to get the gradients.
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
            # Update the running gradient averages before taking the Adam step.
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

    def __init__(self, n_components):
        self.k = n_components

    def fit(self, X):
        self.mean = X.mean(axis=0)
        # Center the data before finding the directions with the most spread.
        _, s, vt = np.linalg.svd(X - self.mean, full_matrices=False)
        var = s ** 2 / max(1, X.shape[0] - 1)
        self.components = vt[: self.k]
        self.explained_variance_ratio = var[: self.k] / var.sum()
        return self

    def transform(self, X):
        return (X - self.mean) @ self.components.T


def roc_auc(y, score):
    y = np.asarray(y).astype(bool)
    ranks = average_ranks(np.asarray(score, float))
    positive_count, negative_count = y.sum(), (~y).sum()
    if positive_count == 0 or negative_count == 0:
        return float("nan")
    return float((ranks[y].sum() - positive_count * (positive_count + 1) / 2) / (positive_count * negative_count))


def log_loss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def group_kfold(groups, k=5, seed=0):
    # Give every state from the same scenario the same fold number.
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(unique_groups, rng.permutation(unique_groups.size) % k))
    fold = np.array([fold_of[group] for group in groups])
    for fold_index in range(k):
        yield np.flatnonzero(fold != fold_index), np.flatnonzero(fold == fold_index)


def ridge_fit(X, y, lam=1.0):
    # Add a column of ones for the intercept and leave it out of the penalty.
    scaler = Standardizer().fit(X)
    design_matrix = np.hstack([np.ones((X.shape[0], 1)), scaler.transform(X)])
    penalty = lam * np.eye(design_matrix.shape[1])
    penalty[0, 0] = 0
    # Solve for all ridge weights in one step.
    weights = np.linalg.solve(design_matrix.T @ design_matrix + penalty, design_matrix.T @ y)
    return scaler, weights
