"""Episode-level comparison of the baseline and improved Type B policies.

Each scenario (ship layout, start, lost-bot location, bot RNG seed) is run once
under each policy, so episodes are naturally *paired*. The analysis therefore
works on the per-scenario difference

    d = moves(baseline) - moves(improved)          (positive = improved is better)

and tests H0: E[d] = 0 with a paired t-test, a Wilcoxon signed-rank test and a
sign-flip permutation test (the last two do not assume normality; move counts
are heavy-tailed). Because move counts are roughly multiplicative, the same
tests are repeated on log(moves_baseline / moves_improved).

Episodes that hit the round limit (status != "found") have unknown completion
times. The primary analysis uses scenarios where both policies found the lost
bot; a sensitivity analysis treats unfinished episodes as finishing exactly at
the cap (a lower bound on their true move count) and reports failure counts
with an exact McNemar test.

Usage (from the repo root):
    python -m Project3.compare_episodes --episodes Project3/episodes --out Project3/results/episode_level
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .analysis_common import (BASELINE, IMPROVED, load_metadata, pair_episodes,
                              summarize_paired)


def mcnemar_exact(b, c):
    """Exact two-sided McNemar test on discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * p))


def analyze(episode_dir, out_dir, make_plots=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_metadata(episode_dir)
    pairs = pair_episodes(rows)
    if not pairs:
        raise SystemExit("no paired scenarios found")

    keys = list(pairs)
    base = np.array([pairs[k][BASELINE]["moves"] for k in keys], float)
    imp = np.array([pairs[k][IMPROVED]["moves"] for k in keys], float)
    base_scans = np.array([pairs[k][BASELINE]["scans"] for k in keys], float)
    imp_scans = np.array([pairs[k][IMPROVED]["scans"] for k in keys], float)
    fb = np.array([pairs[k][BASELINE]["found"] for k in keys])
    fi = np.array([pairs[k][IMPROVED]["found"] for k in keys])
    both = fb & fi

    res = dict(
        n_episode_files=len(rows), n_pairs=len(keys),
        n_unpaired=len(rows) - 2 * len(keys),
        found_rate=dict(baseline=float(fb.mean()), improved=float(fi.mean())),
        failures=dict(baseline_only=int((~fb & fi).sum()), improved_only=int((fb & ~fi).sum()),
                      both=int((~fb & ~fi).sum()),
                      mcnemar_exact_p=mcnemar_exact(int((~fb & fi).sum()), int((fb & ~fi).sum()))),
        n_both_found=int(both.sum()),
    )

    def describe(x):
        return dict(mean=float(x.mean()), median=float(np.median(x)), sd=float(x.std(ddof=1)),
                    q25=float(np.quantile(x, .25)), q75=float(np.quantile(x, .75)),
                    min=float(x.min()), max=float(x.max()))

    if both.sum() >= 2:
        b, i = base[both], imp[both]
        res["moves_baseline"] = describe(b)
        res["moves_improved"] = describe(i)
        res["primary_moves_diff"] = summarize_paired(b - i)
        pos = (b > 0) & (i > 0)
        res["log_ratio_moves"] = summarize_paired(np.log(b[pos] / i[pos]))
        res["log_ratio_moves"]["geometric_mean_ratio"] = float(np.exp(res["log_ratio_moves"]["mean"]))
        # Project 2's discovery cost: moves + 0.5 x detector scans (what Improved optimizes).
        res["secondary_discovery_cost_diff"] = summarize_paired(
            (b + 0.5 * base_scans[both]) - (i + 0.5 * imp_scans[both]))
        res["scans_baseline_mean"] = float(base_scans[both].mean())
        res["scans_improved_mean"] = float(imp_scans[both].mean())
        res["secondary_total_actions_diff"] = summarize_paired(
            (b + base_scans[both]) - (i + imp_scans[both]))
    # Sensitivity: unfinished episodes counted at their (censored) move count.
    res["sensitivity_all_pairs_censored_at_cap"] = summarize_paired(base - imp)

    (out_dir / "episode_level_results.json").write_text(json.dumps(res, indent=2))
    with open(out_dir / "paired_moves.csv", "w") as f:
        f.write("seed,grid_size,scenario_id,baseline_moves,improved_moves,baseline_found,improved_found\n")
        for k, b_, i_, x, y in zip(keys, base, imp, fb, fi):
            f.write(f"{k[0]},{k[1]},{k[2]},{int(b_)},{int(i_)},{int(x)},{int(y)}\n")
    (out_dir / "episode_level_summary.md").write_text(markdown_summary(res))
    if make_plots:
        plot(base[both], imp[both], out_dir)
    return res


def _fmt_p(p):
    return "n/a" if p is None or (isinstance(p, float) and math.isnan(p)) else (
        "< 1e-4" if p < 1e-4 else f"{p:.4f}")


def markdown_summary(r):
    lines = ["# Episode-level comparison", "",
             f"Paired scenarios: **{r['n_pairs']}** (unpaired files ignored: {r['n_unpaired']}).",
             f"Found rate: baseline {r['found_rate']['baseline']:.3f}, improved {r['found_rate']['improved']:.3f}. "
             f"Failure discordance (baseline-only / improved-only): {r['failures']['baseline_only']} / "
             f"{r['failures']['improved_only']}, exact McNemar p = {_fmt_p(r['failures']['mcnemar_exact_p'])}.", ""]
    if "primary_moves_diff" in r:
        mb, mi, d, lr = r["moves_baseline"], r["moves_improved"], r["primary_moves_diff"], r["log_ratio_moves"]
        lines += [
            f"Scenarios where both found the lost bot: **{r['n_both_found']}**.", "",
            "| | Baseline | Improved |", "|---|---|---|",
            f"| Mean moves | {mb['mean']:.1f} | {mi['mean']:.1f} |",
            f"| Median moves (IQR) | {mb['median']:.0f} ({mb['q25']:.0f}-{mb['q75']:.0f}) | "
            f"{mi['median']:.0f} ({mi['q25']:.0f}-{mi['q75']:.0f}) |", "",
            "Paired difference d = baseline - improved (positive = improved needs fewer moves):", "",
            f"- mean d = {d['mean']:.2f}, 95% bootstrap CI [{d['mean_ci95'][0]:.2f}, {d['mean_ci95'][1]:.2f}]",
            f"- median d = {d['median']:.1f}, 95% CI [{d['median_ci95'][0]:.1f}, {d['median_ci95'][1]:.1f}]",
            f"- improved better in {100*d['frac_positive']:.1f}% of scenarios, worse in {100*d['frac_negative']:.1f}%, tied {100*d['frac_zero']:.1f}%",
            f"- paired t = {d['t_test']['t']:.2f} (df {d['t_test']['df']}), p = {_fmt_p(d['t_test']['p'])}",
            f"- Wilcoxon signed-rank z = {d['wilcoxon']['z']:.2f}, p = {_fmt_p(d['wilcoxon']['p'])}",
            f"- sign-flip permutation p = {_fmt_p(d['sign_flip_p'])}",
            f"- effect size Cohen's d_z = {d['cohens_dz']:.2f}",
            f"- geometric-mean ratio baseline/improved = {lr['geometric_mean_ratio']:.3f} "
            f"(log-ratio Wilcoxon p = {_fmt_p(lr['wilcoxon']['p'])})", "",
            f"Detector scans: baseline mean {r['scans_baseline_mean']:.1f}, improved mean {r['scans_improved_mean']:.1f}. "
            f"Discovery cost (moves + 0.5 x scans), baseline - improved: mean "
            f"{r['secondary_discovery_cost_diff']['mean']:.1f}, 95% CI [{r['secondary_discovery_cost_diff']['mean_ci95'][0]:.1f}, "
            f"{r['secondary_discovery_cost_diff']['mean_ci95'][1]:.1f}], Wilcoxon p = "
            f"{_fmt_p(r['secondary_discovery_cost_diff']['wilcoxon']['p'])}.", ""]
    s = r["sensitivity_all_pairs_censored_at_cap"]
    lines += [f"Sensitivity (all pairs, unfinished episodes counted at the cap): mean d = {s['mean']:.2f}, "
              f"Wilcoxon p = {_fmt_p(s['wilcoxon']['p'])}.", ""]
    return "\n".join(lines)


def plot(b, i, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    lim = [max(1, min(b.min(), i.min())), max(b.max(), i.max())]
    ax[0].scatter(b, i, s=10, alpha=.6, color="#3b6ea8")
    ax[0].plot(lim, lim, color="#888", lw=1, ls="--")
    ax[0].set(xscale="log", yscale="log", xlabel="Baseline moves", ylabel="Improved moves",
              title="Same scenario, both policies")
    d = b - i
    ax[1].hist(d, bins=40, color="#3b6ea8")
    ax[1].axvline(0, color="#888", ls="--", lw=1)
    ax[1].axvline(np.median(d), color="#c0504d", lw=1.5, label=f"median {np.median(d):.0f}")
    ax[1].set(xlabel="Baseline - improved moves", ylabel="Scenarios", title="Paired differences")
    ax[1].legend(frameon=False)
    for x, lab, c in ((b, "Baseline", "#888"), (i, "Improved", "#3b6ea8")):
        xs = np.sort(x)
        ax[2].step(xs, np.arange(1, xs.size + 1) / xs.size, where="post", label=lab, color=c)
    ax[2].set(xscale="log", xlabel="Moves to find lost bot", ylabel="Fraction of scenarios",
              title="Empirical CDF")
    ax[2].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "episode_level.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, default=Path(__file__).resolve().parent / "episodes")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "episode_level")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    analyze(a.episodes, a.out, make_plots=not a.no_plots)
    print((a.out / "episode_level_summary.md").read_text())
