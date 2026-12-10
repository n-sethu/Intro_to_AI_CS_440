import argparse
import json
import math
from pathlib import Path

import numpy as np

from .analysis_common import (BASELINE, IMPROVED, load_metadata, pair_episodes,
                              summarize_paired)


def mcnemar_exact(b, c):
    baseline_only_failures = b
    improved_only_failures = c
    discordant_count = baseline_only_failures + improved_only_failures
    if discordant_count == 0:
        return 1.0
    smaller_count = min(baseline_only_failures, improved_only_failures)
    # Under equal failure rates, each discordant pair is like one fair coin flip.
    tail_combinations = 0
    for failure_count in range(smaller_count + 1):
        tail_combinations += math.comb(discordant_count, failure_count)
    tail_probability = tail_combinations / 2 ** discordant_count
    return float(min(1.0, 2 * tail_probability))


def analyze(episode_dir, out_dir, make_plots=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Read the final counts from each file. We do not need the saved grids here.
    episode_metadata = load_metadata(episode_dir)
    pairs = pair_episodes(episode_metadata)
    if not pairs:
        raise SystemExit("no paired scenarios found")

    # Use the same scenario order for both bots so each row compares the same ship.
    scenario_keys = list(pairs)
    baseline_moves = np.array([pairs[scenario_key][BASELINE]["moves"] for scenario_key in scenario_keys], float)
    improved_moves = np.array([pairs[scenario_key][IMPROVED]["moves"] for scenario_key in scenario_keys], float)
    baseline_scans = np.array([pairs[scenario_key][BASELINE]["scans"] for scenario_key in scenario_keys], float)
    improved_scans = np.array([pairs[scenario_key][IMPROVED]["scans"] for scenario_key in scenario_keys], float)
    baseline_found = np.array([pairs[scenario_key][BASELINE]["found"] for scenario_key in scenario_keys])
    improved_found = np.array([pairs[scenario_key][IMPROVED]["found"] for scenario_key in scenario_keys])
    # A paired move count is only complete if both bots found the target.
    both_found = baseline_found & improved_found

    # Count the three ways a pair can include an unfinished search.
    baseline_only_failures = int((~baseline_found & improved_found).sum())
    improved_only_failures = int((baseline_found & ~improved_found).sum())
    both_failed = int((~baseline_found & ~improved_found).sum())

    results = {
        "n_episode_files": len(episode_metadata),
        "n_pairs": len(scenario_keys),
        "n_unpaired": len(episode_metadata) - 2 * len(scenario_keys),
        "found_rate": {
            "baseline": float(baseline_found.mean()),
            "improved": float(improved_found.mean()),
        },
        "failures": {
            "baseline_only": baseline_only_failures,
            "improved_only": improved_only_failures,
            "both": both_failed,
            "mcnemar_exact_p": mcnemar_exact(baseline_only_failures, improved_only_failures),
        },
        "n_both_found": int(both_found.sum()),
    }

    def describe(values):
        return dict(mean=float(values.mean()), median=float(np.median(values)), sd=float(values.std(ddof=1)),
                    q25=float(np.quantile(values, .25)), q75=float(np.quantile(values, .75)),
                    min=float(values.min()), max=float(values.max()))

    # Use completed pairs when comparing actual moves to find the lost bot.
    if both_found.sum() >= 2:
        completed_baseline_moves = baseline_moves[both_found]
        completed_improved_moves = improved_moves[both_found]
        completed_baseline_scans = baseline_scans[both_found]
        completed_improved_scans = improved_scans[both_found]
        results["moves_baseline"] = describe(completed_baseline_moves)
        results["moves_improved"] = describe(completed_improved_moves)

        # A positive difference means the improved bot used fewer moves.
        move_differences = completed_baseline_moves - completed_improved_moves
        results["primary_moves_diff"] = summarize_paired(move_differences)

        # Compare relative move counts only where the log ratio is defined.
        positive_move_counts = (completed_baseline_moves > 0) & (completed_improved_moves > 0)
        move_ratios = (
            completed_baseline_moves[positive_move_counts]
            / completed_improved_moves[positive_move_counts]
        )
        log_ratio_summary = summarize_paired(np.log(move_ratios))
        log_ratio_summary["geometric_mean_ratio"] = float(np.exp(log_ratio_summary["mean"]))
        results["log_ratio_moves"] = log_ratio_summary

        # Project 2 counts each detector scan as half a move for discovery cost.
        baseline_cost = completed_baseline_moves + 0.5 * completed_baseline_scans
        improved_cost = completed_improved_moves + 0.5 * completed_improved_scans
        results["secondary_discovery_cost_diff"] = summarize_paired(baseline_cost - improved_cost)
        results["scans_baseline_mean"] = float(completed_baseline_scans.mean())
        results["scans_improved_mean"] = float(completed_improved_scans.mean())

        # Also report the difference if moves and scans have equal cost.
        baseline_actions = completed_baseline_moves + completed_baseline_scans
        improved_actions = completed_improved_moves + completed_improved_scans
        results["secondary_total_actions_diff"] = summarize_paired(baseline_actions - improved_actions)

    # Sensitivity: unfinished episodes counted at their (censored) move count.
    results["sensitivity_all_pairs_censored_at_cap"] = summarize_paired(baseline_moves - improved_moves)

    (out_dir / "episode_level_results.json").write_text(json.dumps(results, indent=2))
    with open(out_dir / "paired_moves.csv", "w") as csv_file:
        csv_file.write("seed,grid_size,scenario_id,baseline_moves,improved_moves,baseline_found,improved_found\n")
        # Write the same row order as the paired arrays above.
        for row_index, scenario_key in enumerate(scenario_keys):
            seed, grid_size, scenario_id = scenario_key
            csv_file.write(
                f"{seed},{grid_size},{scenario_id},"
                f"{int(baseline_moves[row_index])},{int(improved_moves[row_index])},"
                f"{int(baseline_found[row_index])},{int(improved_found[row_index])}\n"
            )
    (out_dir / "episode_level_summary.md").write_text(markdown_summary(results))
    # Plot the same completed pairs used in the main comparison.
    if make_plots:
        plot(baseline_moves[both_found], improved_moves[both_found], out_dir)
    return results


def _fmt_p(p_value):
    if p_value is None or (isinstance(p_value, float) and math.isnan(p_value)):
        return "n/a"
    if p_value < 1e-4:
        return "< 1e-4"
    return f"{p_value:.4f}"


def markdown_summary(r):
    results = r
    lines = ["# Episode-level comparison", "",
             f"Paired scenarios: **{results['n_pairs']}** (unpaired files ignored: {results['n_unpaired']}).",
             f"Found rate: baseline {results['found_rate']['baseline']:.3f}, improved {results['found_rate']['improved']:.3f}. "
             f"Failure discordance (baseline-only / improved-only): {results['failures']['baseline_only']} / "
             f"{results['failures']['improved_only']}, exact McNemar p = {_fmt_p(results['failures']['mcnemar_exact_p'])}.", ""]
    if "primary_moves_diff" in results:
        baseline_summary, improved_summary, move_difference, log_ratio = results["moves_baseline"], results["moves_improved"], results["primary_moves_diff"], results["log_ratio_moves"]
        lines += [
            f"Scenarios where both found the lost bot: **{results['n_both_found']}**.", "",
            "| | Baseline | Improved |", "|---|---|---|",
            f"| Mean moves | {baseline_summary['mean']:.1f} | {improved_summary['mean']:.1f} |",
            f"| Median moves (IQR) | {baseline_summary['median']:.0f} ({baseline_summary['q25']:.0f}-{baseline_summary['q75']:.0f}) | "
            f"{improved_summary['median']:.0f} ({improved_summary['q25']:.0f}-{improved_summary['q75']:.0f}) |", "",
            "Paired difference d = baseline - improved (positive = improved needs fewer moves):", "",
            f"- mean d = {move_difference['mean']:.2f}, 95% bootstrap CI [{move_difference['mean_ci95'][0]:.2f}, {move_difference['mean_ci95'][1]:.2f}]",
            f"- median d = {move_difference['median']:.1f}, 95% CI [{move_difference['median_ci95'][0]:.1f}, {move_difference['median_ci95'][1]:.1f}]",
            f"- improved better in {100*move_difference['frac_positive']:.1f}% of scenarios, worse in {100*move_difference['frac_negative']:.1f}%, tied {100*move_difference['frac_zero']:.1f}%",
            f"- paired t = {move_difference['t_test']['t']:.2f} (df {move_difference['t_test']['df']}), p = {_fmt_p(move_difference['t_test']['p'])}",
            f"- Wilcoxon signed-rank z = {move_difference['wilcoxon']['z']:.2f}, p = {_fmt_p(move_difference['wilcoxon']['p'])}",
            f"- sign-flip permutation p = {_fmt_p(move_difference['sign_flip_p'])}",
            f"- effect size Cohen's d_z = {move_difference['cohens_dz']:.2f}",
            f"- geometric-mean ratio baseline/improved = {log_ratio['geometric_mean_ratio']:.3f} "
            f"(log-ratio Wilcoxon p = {_fmt_p(log_ratio['wilcoxon']['p'])})", "",
            f"Detector scans: baseline mean {results['scans_baseline_mean']:.1f}, improved mean {results['scans_improved_mean']:.1f}. "
            f"Discovery cost (moves + 0.5 x scans), baseline - improved: mean "
            f"{results['secondary_discovery_cost_diff']['mean']:.1f}, 95% CI [{results['secondary_discovery_cost_diff']['mean_ci95'][0]:.1f}, "
            f"{results['secondary_discovery_cost_diff']['mean_ci95'][1]:.1f}], Wilcoxon p = "
            f"{_fmt_p(results['secondary_discovery_cost_diff']['wilcoxon']['p'])}.", ""]
    sensitivity_results = results["sensitivity_all_pairs_censored_at_cap"]
    lines += [f"Sensitivity (all pairs, unfinished episodes counted at the cap): mean d = {sensitivity_results['mean']:.2f}, "
              f"Wilcoxon p = {_fmt_p(sensitivity_results['wilcoxon']['p'])}.", ""]
    return "\n".join(lines)


def plot(b, i, out_dir):
    baseline_moves = b
    improved_moves = i
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    # Use the same limits on both axes so the diagonal shows equal move counts.
    move_limits = [max(1, min(baseline_moves.min(), improved_moves.min())), max(baseline_moves.max(), improved_moves.max())]
    axes[0].scatter(baseline_moves, improved_moves, s=10, alpha=.6, color="#3b6ea8")
    axes[0].plot(move_limits, move_limits, color="#888", lw=1, ls="--")
    axes[0].set(xscale="log", yscale="log", xlabel="Baseline moves", ylabel="Improved moves",
              title="Same scenario, both policies")
    move_differences = baseline_moves - improved_moves
    axes[1].hist(move_differences, bins=40, color="#3b6ea8")
    axes[1].axvline(0, color="#888", ls="--", lw=1)
    axes[1].axvline(np.median(move_differences), color="#c0504d", lw=1.5, label=f"median {np.median(move_differences):.0f}")
    axes[1].set(xlabel="Baseline - improved moves", ylabel="Scenarios", title="Paired differences")
    axes[1].legend(frameon=False)
    for move_counts, policy_label, color in ((baseline_moves, "Baseline", "#888"), (improved_moves, "Improved", "#3b6ea8")):
        sorted_moves = np.sort(move_counts)
        axes[2].step(sorted_moves, np.arange(1, sorted_moves.size + 1) / sorted_moves.size, where="post", label=policy_label, color=color)
    axes[2].set(xscale="log", xlabel="Moves to find lost bot", ylabel="Fraction of scenarios",
              title="Empirical CDF")
    axes[2].legend(frameon=False)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "episode_level.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare moves, scans, and success across paired episodes.", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=Path, default=Path(__file__).resolve().parent / "episodes")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "episode_level")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    analyze(args.episodes, args.out, make_plots=not args.no_plots)
    print((args.out / "episode_level_summary.md").read_text())
