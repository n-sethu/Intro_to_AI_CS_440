"""State-level analysis: can a single state tell us which policy produced it?

Design
------
* Two samplings of states (both exclude round 0, which is identical for both
  policies, and the terminal "found" snapshot):
    - matched (primary): for each paired scenario, pick up to K move counts m
      in the range both policies reach and take each policy's latest state with
      at most m moves (rounds can contain many moves, so exact ties are rare). Both
      classes then have the same layouts and the same progress distribution,
      so any separability comes from how the belief and the bot's position are
      arranged, not from "the baseline runs longer".
    - all: up to K uniformly sampled states per episode. Shows how separable the
      policies are in practice, progress included.
* Cross-validation is grouped by scenario: both episodes of a scenario, and
  every state from them, are always in the same fold. Otherwise a classifier
  could match near-duplicate states from the same trajectory or layout.
* Models (all hand-written in analysis_common): majority class; L2 logistic
  regression on several feature sets; logistic regression on PCA components of
  the egocentric belief map; a one-hidden-layer MLP as a nonlinear check.
* Explanation: standardized mean differences (SMD) of every feature between
  policies on the matched sample, with scenario-clustered bootstrap CIs;
  standardized logistic coefficients; mean egocentric belief maps per policy.

Usage (from the repo root):
    python -m Project3.classify_states --episodes Project3/episodes --out Project3/results/state_level
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .analysis_common import (BASELINE, IMPROVED, PCA, LogisticRegression, MLPClassifier,
                              group_kfold, load_episode, log_loss, pair_episodes,
                              load_metadata, roc_auc)
from .state_features import (EGO_RADIUS, PROGRESS_NAMES, STRUCTURAL_NAMES, TABULAR_NAMES,
                             decision_state_baseline, egocentric_belief, structural_features,
                             tabular_from_state)

# Features whose value depends on whether the bot has already scanned its own cell.
TIMING_FEATURES = ("belief_at_bot", "shortest_path_distance_to_peak", "neighbor_belief_mass")


POLS = (BASELINE, IMPROVED)


# --------------------------------------------------------------------------
# Dataset construction
# --------------------------------------------------------------------------

def _usable_rounds(ep):
    """Round indices that are neither the shared initial state nor terminal."""
    T = len(ep["move_counts"])
    last = T - 1 if ep["found"] else T
    return np.arange(1, last)


def _state(pol, ep, t, align):
    """State tensor and tabular features for round t under the chosen alignment."""
    if align == "decision" and pol == BASELINE:
        st = decision_state_baseline(ep["states"][t], ep["states"][t + 1])
        return st, tabular_from_state(st)
    return ep["states"][t], ep["tabular_features"][t]


def build_dataset(episode_dir, per_episode=40, seed=0, mode="matched", align="decision"):
    rng = np.random.default_rng(seed)
    pairs = pair_episodes(load_metadata(episode_dir))
    X, P, E, y, g, rounds = [], [], [], [], [], []
    for gi, (key, pair) in enumerate(pairs.items()):
        eps = {pol: load_episode(pair[pol]["path"], ("states", "tabular_features", "move_counts",
                                                     "scan_counts", "found"))
               for pol in (BASELINE, IMPROVED)}
        picks = {}
        rounds_ok = {pol: _usable_rounds(ep) for pol, ep in eps.items()}
        if align == "decision":  # Baseline needs the next snapshot's post-scan belief
            last = rounds_ok[BASELINE].max(initial=0)
            rounds_ok[BASELINE] = rounds_ok[BASELINE][rounds_ok[BASELINE] + 1 <= last]
        if mode == "matched":
            # A Project 2 round can contain many moves, so exact move counts rarely
            # coincide. Pick target move counts m reachable by both policies and take,
            # for each policy, its last usable state with move count <= m.
            rs = rounds_ok
            if any(r.size == 0 for r in rs.values()):
                continue
            mcs = {pol: eps[pol]["move_counts"][rs[pol]] for pol in eps}
            lo = max(int(m.min()) for m in mcs.values())
            hi = min(int(m.max()) for m in mcs.values())
            if hi < lo:
                continue
            targets = rng.choice(np.arange(lo, hi + 1), size=min(per_episode, hi - lo + 1), replace=False)
            seen, pairs_t = set(), []
            for m in sorted(targets):
                pick = tuple(int(rs[pol][np.searchsorted(mcs[pol], m, side="right") - 1]) for pol in POLS)
                if pick not in seen:
                    seen.add(pick); pairs_t.append(pick)
            for j, pol in enumerate(POLS):
                picks[pol] = [pt[j] for pt in pairs_t]
        else:
            for pol, ep in eps.items():
                r = rounds_ok[pol]
                picks[pol] = rng.choice(r, size=min(per_episode, r.size), replace=False).tolist() if r.size else []
        for label, pol in enumerate((BASELINE, IMPROVED)):
            ep = eps[pol]
            for t in picks[pol]:
                st, tab = _state(pol, ep, t, align)
                X.append(structural_features(st, tab))
                E.append(egocentric_belief(st))
                P.append([ep["move_counts"][t], ep["scan_counts"][t]])
                y.append(label); g.append(gi); rounds.append(t)
    return dict(X=np.array(X), E=np.array(E, np.float32), P=np.array(P, float),
                y=np.array(y, float), groups=np.array(g), rounds=np.array(rounds),
                feature_names=np.array(STRUCTURAL_NAMES), progress_names=np.array(PROGRESS_NAMES))


# --------------------------------------------------------------------------
# Models and cross-validation
# --------------------------------------------------------------------------

class PCALogistic:
    def __init__(self, k=20, extra=None, lam=1e-3):
        self.k, self.lam = k, lam

    def fit(self, Xe, y):
        self.pca = PCA(self.k).fit(Xe)
        self.lr = LogisticRegression(self.lam).fit(self.pca.transform(Xe), y)
        return self

    def predict_proba(self, Xe):
        return self.lr.predict_proba(self.pca.transform(Xe))


def feature_sets(ds, n_tab=len(TABULAR_NAMES)):
    X, P, E = ds["X"], ds["P"], ds["E"]
    keep = [i for i, n in enumerate(STRUCTURAL_NAMES) if n not in TIMING_FEATURES]
    return {
        "progress only (moves, scans so far)": ("lr", P),
        "tabular 10 (shared with regression)": ("lr", X[:, :n_tab]),
        "structural 21 (tabular + bands + coverage)": ("lr", X),
        f"egocentric belief map PCA-20 ({2*EGO_RADIUS+1}x{2*EGO_RADIUS+1} crop)": ("pca", E),
        "structural 21 + egocentric PCA-20": ("pca+", (X, E)),
        "structural 21, MLP (nonlinear check)": ("mlp", X),
        "structural 21 + progress": ("lr", np.hstack([X, P])),
        "structural without scan-timing features (ablation)": ("lr", X[:, keep]),
    }


def _fit_predict(kind, data, tr, te, y):
    if kind == "lr":
        return LogisticRegression().fit(data[tr], y[tr]).predict_proba(data[te])
    if kind == "mlp":
        return MLPClassifier().fit(data[tr], y[tr]).predict_proba(data[te])
    if kind == "pca":
        return PCALogistic().fit(data[tr], y[tr]).predict_proba(data[te])
    if kind == "pca+":
        X, E = data
        pca = PCA(20).fit(E[tr])
        Z = np.hstack([X, pca.transform(E)])
        return LogisticRegression().fit(Z[tr], y[tr]).predict_proba(Z[te])
    raise ValueError(kind)


def cross_validate(ds, k=5, seed=0):
    y, groups = ds["y"], ds["groups"]
    results = {}
    folds = list(group_kfold(groups, k, seed))
    maj = []
    for tr, te in folds:
        maj.append(np.mean(y[te] == (y[tr].mean() >= 0.5)))
    results["majority class"] = dict(accuracy=float(np.mean(maj)), auc=0.5, log_loss=None)
    oof_store = {}
    for name, (kind, data) in feature_sets(ds).items():
        oof = np.zeros_like(y)
        for tr, te in folds:
            oof[te] = _fit_predict(kind, data, tr, te, y)
        fold_acc = [np.mean((oof[te] >= .5) == y[te]) for _, te in folds]
        # Episode-level vote: average log-odds of the sampled states of each episode.
        ep_id = groups * 2 + y.astype(int)
        lo = np.log(np.clip(oof, 1e-9, 1 - 1e-9) / np.clip(1 - oof, 1e-9, 1))
        ep_ids = np.unique(ep_id)
        ep_score = np.array([lo[ep_id == e].mean() for e in ep_ids])
        ep_y = ep_ids % 2
        results[name] = dict(
            accuracy=float(np.mean((oof >= .5) == y)),
            accuracy_fold_sd=float(np.std(fold_acc, ddof=1)),
            auc=roc_auc(y, oof), log_loss=log_loss(y, oof),
            episode_vote_accuracy=float(np.mean((ep_score > 0) == ep_y)),
        )
        oof_store[name] = oof
    return results, oof_store


# --------------------------------------------------------------------------
# Explanation
# --------------------------------------------------------------------------

def smd_table(ds, n_boot=2000, seed=0):
    """Standardized mean difference (improved - baseline)/pooled sd per feature,
    with a bootstrap CI that resamples whole scenarios."""
    X = np.hstack([ds["X"], ds["P"]])
    names = list(ds["feature_names"]) + list(ds["progress_names"])
    y, g = ds["y"].astype(bool), ds["groups"]

    def smd(idx):
        a, b = X[idx][~y[idx]], X[idx][y[idx]]
        sd = np.sqrt((a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1)) / 2)
        sd[sd < 1e-12] = np.inf
        return (b.mean(axis=0) - a.mean(axis=0)) / sd

    point = smd(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    uniq = np.unique(g)
    members = {u: np.flatnonzero(g == u) for u in uniq}
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        boots.append(smd(np.concatenate([members[u] for u in pick])))
    lo, hi = np.quantile(np.array(boots), [.025, .975], axis=0)
    means_b = X[~y].mean(axis=0); means_i = X[y].mean(axis=0)
    rows = [dict(feature=n, mean_baseline=float(mb), mean_improved=float(mi), smd=float(s),
                 ci95=(float(l), float(h)))
            for n, mb, mi, s, l, h in zip(names, means_b, means_i, point, lo, hi)]
    return sorted(rows, key=lambda r: -abs(r["smd"]))


def accuracy_by_progress(ds, oof, n_bins=5):
    moves = ds["P"][:, 0]
    edges = np.unique(np.quantile(moves, np.linspace(0, 1, n_bins + 1)))
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (moves >= lo) & (moves <= hi if hi == edges[-1] else moves < hi)
        if m.sum():
            out.append(dict(moves_from=float(lo), moves_to=float(hi), n=int(m.sum()),
                            accuracy=float(np.mean((oof[m] >= .5) == ds["y"][m])),
                            auc=roc_auc(ds["y"][m], oof[m])))
    return out


def full_fit_coefficients(ds):
    lr = LogisticRegression().fit(ds["X"], ds["y"])
    rows = [dict(feature=n, coef_per_sd=float(c)) for n, c in zip(ds["feature_names"], lr.coef_standardized)]
    return sorted(rows, key=lambda r: -abs(r["coef_per_sd"]))


# --------------------------------------------------------------------------
# Report outputs
# --------------------------------------------------------------------------

def plots(ds, smd_rows, prog_rows, out_dir, tag):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return
    y = ds["y"].astype(bool)
    R = 2 * EGO_RADIUS + 1
    mb = np.expm1(ds["E"][~y]).mean(axis=0).reshape(R, R)
    mi = np.expm1(ds["E"][y]).mean(axis=0).reshape(R, R)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    vmax = max(mb.max(), mi.max())
    for a, m, t in ((ax[0], mb, "Baseline"), (ax[1], mi, "Improved")):
        im = a.imshow(m, cmap="Blues", vmin=0, vmax=vmax)
        a.set_title(f"{t}: mean belief around bot\n(x uniform)")
        a.plot(EGO_RADIUS, EGO_RADIUS, "k+", ms=10)
        fig.colorbar(im, ax=a, fraction=.046)
    diff = mi - mb
    lim = np.abs(diff).max() or 1
    im = ax[2].imshow(diff, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[2].set_title("Improved - baseline")
    ax[2].plot(EGO_RADIUS, EGO_RADIUS, "k+", ms=10)
    fig.colorbar(im, ax=ax[2], fraction=.046)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(out_dir / f"egocentric_belief_{tag}.png", dpi=150); plt.close(fig)

    rows = smd_rows[:15][::-1]
    fig, a = plt.subplots(figsize=(7, 5.5))
    s = np.array([r["smd"] for r in rows])
    lo = np.array([r["ci95"][0] for r in rows]); hi = np.array([r["ci95"][1] for r in rows])
    a.barh(range(len(rows)), s, color=np.where(s > 0, "#3b6ea8", "#c0504d"))
    a.errorbar(s, range(len(rows)), xerr=[s - lo, hi - s], fmt="none", ecolor="#333", lw=1)
    a.set_yticks(range(len(rows)), [r["feature"] for r in rows])
    a.axvline(0, color="#888", lw=1)
    a.set_xlabel("Standardized mean difference (improved - baseline)")
    a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out_dir / f"feature_smd_{tag}.png", dpi=150); plt.close(fig)

    from .analysis_common import Standardizer
    Z = Standardizer().fit(ds["X"]).transform(ds["X"])
    pc = PCA(2).fit(Z)
    T = pc.transform(Z)
    fig, a = plt.subplots(figsize=(6, 5))
    for lab, c, name in ((False, "#888", "Baseline"), (True, "#3b6ea8", "Improved")):
        a.scatter(T[y == lab, 0], T[y == lab, 1], s=5, alpha=.35, color=c, label=name)
    ev = pc.explained_variance_ratio
    a.set(xlabel=f"PC1 ({100*ev[0]:.0f}% var)", ylabel=f"PC2 ({100*ev[1]:.0f}% var)",
          title="Structural features, first two principal components")
    a.legend(frameon=False, markerscale=3)
    a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out_dir / f"pca_structural_{tag}.png", dpi=150); plt.close(fig)


def markdown(tag, ds, cv, smd_rows, prog_rows, coefs):
    n_sc = np.unique(ds["groups"]).size
    lines = [f"## State-level classification ({tag})", "",
             f"{len(ds['y'])} states from {n_sc} paired scenarios "
             f"({int(ds['y'].sum())} improved, {int((1-ds['y']).sum())} baseline). "
             "5-fold cross-validation grouped by scenario.", "",
             "| Representation / model | State accuracy | AUC | Log loss | Episode vote accuracy |",
             "|---|---|---|---|---|"]
    for name, r in cv.items():
        ll = "" if r.get("log_loss") is None else f"{r['log_loss']:.3f}"
        ev = "" if "episode_vote_accuracy" not in r else f"{r['episode_vote_accuracy']:.3f}"
        sd = f" ± {r['accuracy_fold_sd']:.3f}" if "accuracy_fold_sd" in r else ""
        lines.append(f"| {name} | {r['accuracy']:.3f}{sd} | {r['auc']:.3f} | {ll} | {ev} |")
    lines += ["", "Largest standardized mean differences (improved - baseline), scenario-bootstrap 95% CI:", "",
              "| Feature | Baseline mean | Improved mean | SMD | 95% CI |", "|---|---|---|---|---|"]
    for r in smd_rows[:12]:
        lines.append(f"| {r['feature']} | {r['mean_baseline']:.4g} | {r['mean_improved']:.4g} | "
                     f"{r['smd']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] |")
    lines += ["", "Logistic regression on structural features, coefficient per SD (positive = more typical of improved):", ""]
    lines += [f"- {r['feature']}: {r['coef_per_sd']:+.2f}" for r in coefs[:8]]
    lines += ["", "Structural-feature model accuracy by progress (moves so far):", "",
              "| Moves so far | States | Accuracy | AUC |", "|---|---|---|---|"]
    lines += [f"| {r['moves_from']:.0f}-{r['moves_to']:.0f} | {r['n']} | {r['accuracy']:.3f} | {r['auc']:.3f} |"
              for r in prog_rows]
    return "\n".join(lines) + "\n"


CONFIGS = (("matched", "decision"), ("matched", "recorded"), ("all", "decision"))


def run(episode_dir, out_dir, per_episode, seed, make_plots=True):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    md, js = ["# State-level analysis", "",
              "Alignment 'decision' compares both policies right after a scan at the bot's position "
              "(primary). 'recorded' uses the snapshots as stored, where Baseline has not yet scanned "
              "its own cell and Improved has: a recording-time artifact.", ""], {}
    for mode, align in CONFIGS:
        tag = f"{mode}_{align}"
        cache = out_dir / f"dataset_{tag}.npz"
        if cache.exists():
            ds = dict(np.load(cache))
        else:
            ds = build_dataset(episode_dir, per_episode, seed, mode, align)
            np.savez_compressed(cache, **ds)
        print(f"[{tag}] {len(ds['y'])} states", flush=True)
        cv, oof = cross_validate(ds, seed=seed)
        key = "structural 21 (tabular + bands + coverage)"
        smd_rows = smd_table(ds, seed=seed)
        prog = accuracy_by_progress(ds, oof[key])
        coefs = full_fit_coefficients(ds)
        js[tag] = dict(cv=cv, smd=smd_rows, accuracy_by_progress=prog, coefficients=coefs)
        md.append(markdown(f"{mode} sampling, {align} alignment", ds, cv, smd_rows, prog, coefs))
        if make_plots:
            plots(ds, smd_rows, prog, out_dir, tag)
    (out_dir / "state_level_results.json").write_text(json.dumps(js, indent=2))
    (out_dir / "state_level_summary.md").write_text("\n".join(md))
    return js


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, default=Path(__file__).resolve().parent / "episodes")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "state_level")
    ap.add_argument("--per-episode", type=int, default=40, help="states sampled per episode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    run(a.episodes, a.out, a.per_episode, a.seed, not a.no_plots)
    print((a.out / "state_level_summary.md").read_text())
