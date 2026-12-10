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


# Dataset construction

def _usable_rounds(episode):
    snapshot_count = len(episode["move_counts"])
    # Skip the shared starting snapshot and the final snapshot when it found the bot.
    last = snapshot_count - 1 if episode["found"] else snapshot_count
    return np.arange(1, last)


def _state(policy, episode, round_index, align):
    if align == "decision" and policy == BASELINE:
        state = decision_state_baseline(episode["states"][round_index], episode["states"][round_index + 1])
        return state, tabular_from_state(state)
    return episode["states"][round_index], episode["tabular_features"][round_index]


def build_dataset(episode_dir, per_episode=40, seed=0, mode="matched", align="decision"):
    rng = np.random.default_rng(seed)
    pairs = pair_episodes(load_metadata(episode_dir))
    structure_rows = []
    progress_rows = []
    belief_rows = []
    policy_labels = []
    scenario_groups = []
    rounds = []
    for group_index, pair in enumerate(pairs.values()):
        # Load both trajectories before choosing their sample rounds.
        episodes = {policy: load_episode(pair[policy]["path"], ("states", "tabular_features", "move_counts",
                                                     "scan_counts", "found"))
               for policy in (BASELINE, IMPROVED)}
        selected_rounds = {}
        rounds_ok = {policy: _usable_rounds(episode) for policy, episode in episodes.items()}
        if align == "decision":  # Baseline needs the next snapshot's post-scan belief
            last = rounds_ok[BASELINE].max(initial=0)
            rounds_ok[BASELINE] = rounds_ok[BASELINE][rounds_ok[BASELINE] + 1 <= last]
        if mode == "matched":
            # Match each bot at its latest round at or below the same move count.
            usable_rounds = rounds_ok
            if any(round_options.size == 0 for round_options in usable_rounds.values()):
                continue
            usable_move_counts = {policy: episodes[policy]["move_counts"][usable_rounds[policy]] for policy in episodes}
            minimum_moves = max(int(move_counts.min()) for move_counts in usable_move_counts.values())
            maximum_moves = min(int(move_counts.max()) for move_counts in usable_move_counts.values())
            # Skip a pair when the two policies have no overlapping move counts.
            if maximum_moves < minimum_moves:
                continue
            targets = rng.choice(np.arange(minimum_moves, maximum_moves + 1), size=min(per_episode, maximum_moves - minimum_moves + 1), replace=False)
            seen, matched_rounds = set(), []
            for move_count in sorted(targets):
                matched_pair = []
                for policy in POLS:
                    index = np.searchsorted(usable_move_counts[policy], move_count, side="right") - 1
                    matched_pair.append(int(usable_rounds[policy][index]))
                pick = tuple(matched_pair)
                # Several move counts can select the same two snapshots. Keep the pair once.
                if pick not in seen:
                    seen.add(pick)
                    matched_rounds.append(pick)
            for policy_index, policy in enumerate(POLS):
                selected_rounds[policy] = [matched_pair[policy_index] for matched_pair in matched_rounds]
        else:
            for policy in episodes:
                round_options = rounds_ok[policy]
                selected_rounds[policy] = []
                if round_options.size:
                    sample_size = min(per_episode, round_options.size)
                    selected_rounds[policy] = rng.choice(
                        round_options, size=sample_size, replace=False
                    ).tolist()
        # Add the two policies' features and labels in the same order.
        for label, policy in enumerate((BASELINE, IMPROVED)):
            episode = episodes[policy]
            for round_index in selected_rounds[policy]:
                state, tabular_features = _state(policy, episode, round_index, align)
                structure_rows.append(structural_features(state, tabular_features))
                belief_rows.append(egocentric_belief(state))
                progress_rows.append([episode["move_counts"][round_index], episode["scan_counts"][round_index]])
                policy_labels.append(label)
                scenario_groups.append(group_index)
                rounds.append(round_index)
    return dict(X=np.array(structure_rows), E=np.array(belief_rows, np.float32), P=np.array(progress_rows, float),
                y=np.array(policy_labels, float), groups=np.array(scenario_groups), rounds=np.array(rounds),
                feature_names=np.array(STRUCTURAL_NAMES), progress_names=np.array(PROGRESS_NAMES))


# Models and cross-validation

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


def _fit_predict(kind, data, train_indices, test_indices, policy_labels):
    # The PCA models learn their directions from the training fold.
    if kind == "lr":
        model = LogisticRegression()
    elif kind == "mlp":
        model = MLPClassifier()
    elif kind == "pca":
        model = PCALogistic()
    elif kind == "pca+":
        structure, belief_crops = data
        pca = PCA(20).fit(belief_crops[train_indices])
        data = np.hstack([structure, pca.transform(belief_crops)])
        model = LogisticRegression()
    else:
        raise ValueError(kind)

    model.fit(data[train_indices], policy_labels[train_indices])
    return model.predict_proba(data[test_indices])


def cross_validate(ds, k=5, seed=0):
    policy_labels, groups = ds["y"], ds["groups"]
    results = {}
    # Keep nearby states and both policies for each ship in the same fold.
    folds = list(group_kfold(groups, k, seed))
    majority_accuracies = []
    # Use the most common training label as the baseline for each fold.
    for train_indices, test_indices in folds:
        majority_accuracies.append(np.mean(policy_labels[test_indices] == (policy_labels[train_indices].mean() >= 0.5)))
    results["majority class"] = dict(accuracy=float(np.mean(majority_accuracies)), auc=0.5, log_loss=None)
    predictions_by_model = {}
    for name, (kind, data) in feature_sets(ds).items():
        # Fill each row with a prediction from a model trained on other scenarios.
        held_out_predictions = np.zeros_like(policy_labels)
        for train_indices, test_indices in folds:
            held_out_predictions[test_indices] = _fit_predict(kind, data, train_indices, test_indices, policy_labels)
        fold_acc = [np.mean((held_out_predictions[test_indices] >= .5) == policy_labels[test_indices]) for _, test_indices in folds]
        # Episode-level vote: average log-odds of the sampled states of each episode.
        episode_id = groups * 2 + policy_labels.astype(int)
        log_odds = np.log(np.clip(held_out_predictions, 1e-9, 1 - 1e-9) / np.clip(1 - held_out_predictions, 1e-9, 1))
        episode_ids = np.unique(episode_id)
        episode_scores = np.array([log_odds[episode_id == episode].mean() for episode in episode_ids])
        episode_labels = episode_ids % 2
        results[name] = dict(
            accuracy=float(np.mean((held_out_predictions >= .5) == policy_labels)),
            accuracy_fold_sd=float(np.std(fold_acc, ddof=1)),
            auc=roc_auc(policy_labels, held_out_predictions), log_loss=log_loss(policy_labels, held_out_predictions),
            episode_vote_accuracy=float(np.mean((episode_scores > 0) == episode_labels)),
        )
        predictions_by_model[name] = held_out_predictions
    return results, predictions_by_model


# Explanation

def smd_table(ds, n_boot=2000, seed=0):
    features = np.hstack([ds["X"], ds["P"]])
    feature_names = list(ds["feature_names"]) + list(ds["progress_names"])
    is_improved = ds["y"].astype(bool)
    scenario_groups = ds["groups"]

    def standardized_difference(sample_indices):
        # Split the selected feature rows by policy.
        sample_features = features[sample_indices]
        sample_is_improved = is_improved[sample_indices]
        baseline = sample_features[~sample_is_improved]
        improved = sample_features[sample_is_improved]

        # Scale the difference by the usual spread of each feature.
        baseline_variance = baseline.var(axis=0, ddof=1)
        improved_variance = improved.var(axis=0, ddof=1)
        pooled_deviation = np.sqrt((baseline_variance + improved_variance) / 2)
        pooled_deviation[pooled_deviation < 1e-12] = np.inf
        return (improved.mean(axis=0) - baseline.mean(axis=0)) / pooled_deviation

    observed = standardized_difference(np.arange(len(is_improved)))
    rng = np.random.default_rng(seed)
    scenario_ids = np.unique(scenario_groups)
    rows_by_scenario = {
        scenario_id: np.flatnonzero(scenario_groups == scenario_id)
        for scenario_id in scenario_ids
    }

    # Draw whole scenarios so each draw keeps related snapshots together.
    bootstrap_differences = []
    for _ in range(n_boot):
        sampled_scenarios = rng.choice(scenario_ids, size=scenario_ids.size, replace=True)
        sample_indices = np.concatenate([
            rows_by_scenario[scenario_id] for scenario_id in sampled_scenarios
        ])
        bootstrap_differences.append(standardized_difference(sample_indices))
    lower_bounds, upper_bounds = np.quantile(np.array(bootstrap_differences), [.025, .975], axis=0)

    baseline_means = features[~is_improved].mean(axis=0)
    improved_means = features[is_improved].mean(axis=0)
    rows = []
    for index, feature_name in enumerate(feature_names):
        rows.append({
            "feature": feature_name,
            "mean_baseline": float(baseline_means[index]),
            "mean_improved": float(improved_means[index]),
            "smd": float(observed[index]),
            "ci95": (float(lower_bounds[index]), float(upper_bounds[index])),
        })

    # List the largest differences first, whether positive or negative.
    return sorted(rows, key=lambda row: -abs(row["smd"]))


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


# Report outputs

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
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_dir / f"egocentric_belief_{tag}.png", dpi=150)
    plt.close(fig)

    rows = smd_rows[:15][::-1]
    fig, a = plt.subplots(figsize=(7, 5.5))
    s = np.array([r["smd"] for r in rows])
    lo = np.array([r["ci95"][0] for r in rows])
    hi = np.array([r["ci95"][1] for r in rows])
    a.barh(range(len(rows)), s, color=np.where(s > 0, "#3b6ea8", "#c0504d"))
    a.errorbar(s, range(len(rows)), xerr=[s - lo, hi - s], fmt="none", ecolor="#333", lw=1)
    a.set_yticks(range(len(rows)), [r["feature"] for r in rows])
    a.axvline(0, color="#888", lw=1)
    a.set_xlabel("Standardized mean difference (improved - baseline)")
    a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / f"feature_smd_{tag}.png", dpi=150)
    plt.close(fig)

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
    fig.tight_layout()
    fig.savefig(out_dir / f"pca_structural_{tag}.png", dpi=150)
    plt.close(fig)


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
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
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
    parser = argparse.ArgumentParser(description="Predict which search policy produced each saved state.", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=Path, default=Path(__file__).resolve().parent / "episodes")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "state_level")
    parser.add_argument("--per-episode", type=int, default=40, help="states sampled per episode")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    run(args.episodes, args.out, args.per_episode, args.seed, not args.no_plots)
    print((args.out / "state_level_summary.md").read_text())
