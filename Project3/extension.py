import argparse
import json
import math
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from . import p2_adapter as P2
from .analysis_common import (IMPROVED, holm, load_episode, load_metadata, pair_episodes,
                              paired_t_test, roc_auc, scenario_split, summarize_paired,
                              wilcoxon_signed_rank, average_ranks)
from .remaining_moves_model import load_model


# Stage 1: screening

def _snapshots(bot, dead_ends):
    from .generate_episodes import shortest_path_distances, spatial_snapshot, tabular_snapshot
    belief = bot.probabilities
    distances = shortest_path_distances(bot.ship, tuple(bot.position))
    return spatial_snapshot(bot, distances, belief), tabular_snapshot(bot, distances, belief, dead_ends)


def _post_scan_states(bot, target_index, dead_ends):
    from Project2.bots import DetectorResult
    belief = bot.probabilities
    belief = belief / belief.sum()
    # Get the chances of a ping or no ping for each possible lost-bot location.
    ping_log, no_log = bot._sensor_logs(int(target_index))
    with np.errstate(over="ignore"):
        outcome_probabilities = {DetectorResult.PING: float(belief @ np.exp(ping_log)),
                 DetectorResult.NO_PING: float(belief @ np.exp(no_log))}
    outcomes = []
    for scan_result, probability in outcome_probabilities.items():
        if probability <= 1e-12:
            continue
        # Use a copy so trying one scan result cannot change the next trial.
        updated_bot = P2.clone(bot)
        updated_bot.position = tuple(int(x) for x in bot.cells[target_index])
        updated_bot.update_knowledge(scan_result)
        state, features = _snapshots(updated_bot, dead_ends)
        outcomes.append((probability, state, features))
    return float(belief[target_index]), outcomes


def screen_episode(path, n_trials, per_episode, rng, model, action_set="candidates"):
    episode = load_episode(path)
    snapshot_count = len(episode["move_counts"])
    last = snapshot_count - 1 if episode["found"] else snapshot_count
    eligible_rounds = list(range(0, last - 1))  # need the next snapshot to know the chosen target
    if not eligible_rounds:
        return [], 0
    chosen = sorted(rng.choice(eligible_rounds, size=min(per_episode, len(eligible_rounds)), replace=False).tolist())
    scenario = P2.get_scenario(episode["grid_size"], n_trials, episode["seed"], episode["scenario_id"])
    if (int(scenario.layout_seed), int(scenario.bot_seed)) != (int(episode["layout_seed"]), int(episode["bot_seed"])):
        raise P2.AdapterError(f"scenario {episode['scenario_id']} does not match the episode's seeds")
    alpha = float(episode["alpha"])
    dead_ends = None
    candidates, mismatches = [], 0
    for round_index in chosen:
        # Rebuilt from the snapshot (see p2_adapter.bot_from_snapshot for why not replayed).
        bot = P2.bot_from_snapshot(IMPROVED, scenario, alpha, episode["states"][round_index],
                                   episode["move_counts"][round_index], episode["scan_counts"][round_index])
        if dead_ends is None:
            dead_ends = np.array([len(bot.ship.get_open_neighbors(tuple(c))) == 1 for c in bot.cells])
        # The next snapshot tells us which scan target the original policy chose.
        next_position_map = episode["states"][round_index + 1][2]
        target = tuple(int(x) for x in np.unravel_index(np.argmax(next_position_map), next_position_map.shape))
        policy_target_index = bot._cell_index[target]
        current = bot._cell_index[tuple(bot.position)]
        if action_set == "all":
            target_indices = np.arange(len(bot.cells))
        else:
            target_indices = np.asarray(bot._candidates(current))
        # Include the original target even if the shortlist did not contain it.
        target_indices = np.unique(np.append(target_indices, policy_target_index))
        if target_indices.size < 2:
            continue
        distances = P2.path_distances(bot)
        weights, outcome_states, outcome_features = [], [], []
        outcome_targets = []
        for target_index, target_cell in enumerate(target_indices):
            _, outcomes = _post_scan_states(bot, target_cell, dead_ends)
            for probability, outcome_state, features in outcomes:
                weights.append(probability)
                outcome_states.append(outcome_state)
                outcome_features.append(features)
                outcome_targets.append(target_index)
        remaining_moves = np.asarray(model.predict(np.stack(outcome_states), np.stack(outcome_features)), float).ravel()
        # Start with the cost of walking to the scan target.
        expected_moves = distances[target_indices].astype(float)
        # Add each scan outcome's remaining moves, weighted by its probability.
        # Finding the bot at the target adds zero remaining moves.
        np.add.at(expected_moves, outcome_targets, np.asarray(weights) * remaining_moves)
        policy_index = int(np.flatnonzero(target_indices == policy_target_index)[0])
        alternative_indices = [target_index for target_index in range(target_indices.size) if target_index != policy_index]
        # Compare with the lowest-cost target other than the original choice.
        best_index = min(alternative_indices, key=lambda index: expected_moves[index])
        candidates.append(dict(
            key=(int(episode["seed"]), int(episode["grid_size"]), int(episode["scenario_id"])),
            round=int(round_index), moves_so_far=int(episode["move_counts"][round_index]),
            observed_remaining=float(episode["moves_remaining"][round_index]),
            policy_action=target, alt_action=tuple(int(x) for x in bot.cells[target_indices[best_index]]),
            n_actions=int(target_indices.size), q_policy=float(expected_moves[policy_index]), q_alt=float(expected_moves[best_index]),
            dist_policy=int(distances[policy_target_index]), dist_alt=int(distances[target_indices[best_index]]),
            predicted_gain=float(expected_moves[policy_index] - expected_moves[best_index]),
            bot=P2.clone(bot, share_caches=False)))
    return candidates, mismatches


# Stage 2: paired simulation

def simulate_candidate(args):
    candidate, reps, seed, lost_mode, max_rounds, control = args
    starting_bot = candidate["bot"]
    starting_moves = starting_bot.move_actions
    rng = np.random.default_rng(seed)
    belief = np.asarray(starting_bot.probabilities, float)
    belief = belief / belief.sum()
    true_lost = P2.get_lost_bot(starting_bot)
    branches = ("P", "A", "C") if control else ("P", "A")
    moves_by_branch = {k: [] for k in branches}
    capped = {k: 0 for k in branches}
    for _ in range(reps):
        if lost_mode == "belief":
            lost_index = rng.choice(len(belief), p=belief)
            lost = tuple(int(coord) for coord in starting_bot.cells[lost_index])
        else:
            lost = true_lost
        shared_seed = int(rng.integers(2 ** 31))
        # Start every branch with the same lost bot location and random seed.
        for branch in branches:
            bot = P2.clone(starting_bot)
            P2.set_lost_bot(bot, lost)
            P2.reseed(bot, shared_seed)
            # Branch A forces the alternative. Branch C forces the recorded target.
            if branch == "A":
                P2.force_action(bot, candidate["alt_action"])
            elif branch == "C":
                P2.force_action(bot, candidate["policy_action"])
            P2.run_policy(bot, max_rounds)
            capped[branch] += int(not bot.found)
            moves_by_branch[branch].append(bot.move_actions - starting_moves)
    return {k: np.array(v, float) for k, v in moves_by_branch.items()}, capped


def verify(selected, reps, seed, lost_mode, max_rounds, jobs, control=True):
    simulation_arguments = []
    for candidate_index, candidate in enumerate(selected):
        # Give each candidate a separate seed before handing work to the workers.
        candidate_seed = seed * 1_000_003 + candidate_index
        simulation_arguments.append((candidate, reps, candidate_seed, lost_mode, max_rounds, control))
    if jobs > 1:
        with Pool(jobs) as pool:
            simulation_results = pool.map(simulate_candidate, simulation_arguments)
    else:
        simulation_results = [simulate_candidate(arguments) for arguments in simulation_arguments]
    rows = []
    for candidate, (moves_by_branch, capped) in zip(selected, simulation_results):
        move_savings = moves_by_branch["P"] - moves_by_branch["A"]  # positive: alternative needs fewer moves
        row = dict(
            key=list(candidate["key"]), round=candidate["round"], moves_so_far=candidate["moves_so_far"], group=candidate["group"],
            policy_action=list(candidate["policy_action"]), alt_action=list(candidate["alt_action"]),
            dist_policy=candidate["dist_policy"], dist_alt=candidate["dist_alt"], n_actions=candidate["n_actions"],
            predicted_gain=candidate["predicted_gain"], q_policy=candidate["q_policy"], q_alt=candidate["q_alt"],
            mean_moves_policy=float(moves_by_branch["P"].mean()), mean_moves_alt=float(moves_by_branch["A"].mean()),
            realized_gain=float(move_savings.mean()), realized_gain_ci95=_ci(move_savings),
            p_t=paired_t_test(move_savings)["p"], p_wilcoxon=wilcoxon_signed_rank(move_savings)["p"],
            capped=capped,
        )
        # Use the two forced branches to compare targets with the same mechanics.
        if "C" in moves_by_branch:
            control_savings = moves_by_branch["C"] - moves_by_branch["A"]
            row.update(mean_moves_control=float(moves_by_branch["C"].mean()), gain_vs_control=float(control_savings.mean()),
                       gain_vs_control_ci95=_ci(control_savings), p_wilcoxon_vs_control=wilcoxon_signed_rank(control_savings)["p"],
                       control_minus_policy=float((moves_by_branch["C"] - moves_by_branch["P"]).mean()))
        rows.append(row)
    for pvalue_key in ("p_wilcoxon", "p_wilcoxon_vs_control"):
        if rows and pvalue_key in rows[0]:
            for row, adjusted_pvalue in zip(rows, holm([row[pvalue_key] for row in rows])):
                row[pvalue_key + "_holm"] = float(adjusted_pvalue)
    return rows


def _ci(d):
    se = d.std(ddof=1) / math.sqrt(d.size) if d.size > 1 else float("nan")
    return [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)]


# Reporting

def spearman(x, y):
    rx, ry = average_ranks(np.asarray(x)), average_ranks(np.asarray(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def summarize(cands, rows, args):
    top = [r for r in rows if r["group"] == "top"]
    ctl = [r for r in rows if r["group"] == "control"]
    gains = np.array([c["predicted_gain"] for c in cands])

    def block(rs):
        if not rs:
            return {}
        rg = np.array([r["realized_gain"] for r in rs])
        return dict(
            n_states=len(rs), mean_predicted_gain=float(np.mean([r["predicted_gain"] for r in rs])),
            mean_realized_gain=float(rg.mean()),
            n_significant_better=int(sum(r["p_wilcoxon_holm"] < .05 and r["realized_gain"] > 0 for r in rs)),
            n_significant_worse=int(sum(r["p_wilcoxon_holm"] < .05 and r["realized_gain"] < 0 for r in rs)),
            n_realized_positive=int((rg > 0).sum()),
            pooled_state_level_test=summarize_paired(rg) if len(rs) > 1 else None,
        )

    pg = [r["predicted_gain"] for r in rows]
    rg = [r["realized_gain"] for r in rows]
    return dict(
        settings=vars(args) | {"episodes": str(args.episodes), "out": str(args.out)},
        n_screened_states=len(cands),
        frac_screened_with_positive_predicted_gain=float((gains > 0).mean()),
        predicted_gain_quantiles={q: float(np.quantile(gains, q)) for q in (.5, .9, .99, 1.0)},
        top=block(top), control=block(ctl),
        predicted_vs_realized=dict(
            pearson=float(np.corrcoef(pg, rg)[0, 1]) if len(rows) > 2 else None,
            spearman=spearman(pg, rg) if len(rows) > 2 else None,
            auc_predicting_realized_positive=roc_auc(np.array(rg) > 0, pg) if len(rows) > 2 else None),
        mean_control_minus_policy=float(np.mean([r.get("control_minus_policy", np.nan) for r in rows])),
    )


def markdown(s, rows):
    f = lambda x: "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3g}"
    t, c, pv = s["top"], s["control"], s["predicted_vs_realized"]
    lines = ["# Extension: model-suggested alternative scan targets", "",
             f"Screened {s['n_screened_states']} improved-policy states from held-out episodes; "
             f"the model predicts some alternative target beats the policy's target in "
             f"{100*s['frac_screened_with_positive_predicted_gain']:.1f}% of them "
             f"(median predicted gain {f(s['predicted_gain_quantiles'][.5])}, "
             f"max {f(s['predicted_gain_quantiles'][1.0])} moves).", "",
             f"Verification: {s['settings']['reps']} paired repetitions per state, lost bot drawn from "
             f"{'the current belief' if s['settings']['lost_bot'] == 'belief' else 'its true location'}.", "",
             "| | Top predicted-gain states | Control states |", "|---|---|---|"]
    for lab, k in (("States tested", "n_states"), ("Mean predicted gain (moves)", "mean_predicted_gain"),
                   ("Mean realized gain (moves)", "mean_realized_gain"),
                   ("Realized gain > 0", "n_realized_positive"),
                   ("Significantly better (Holm 5%)", "n_significant_better"),
                   ("Significantly worse (Holm 5%)", "n_significant_worse")):
        lines.append(f"| {lab} | {f(t.get(k))} | {f(c.get(k))} |")
    lines += ["", f"Predicted vs realized gain across tested states: Pearson {f(pv['pearson'])}, "
              f"Spearman {f(pv['spearman'])}.",
              f"Mechanics check: forcing the policy's recorded target then continuing differs from the untouched policy "
              f"by {f(s['mean_control_minus_policy'])} moves on average (should be near 0).", "",
              "| Scenario | Round | Policy target (dist) | Alt target (dist) | Pred. gain | Realized gain (95% CI) | Holm p | vs control |",
              "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["predicted_gain"]):
        ci = r["realized_gain_ci95"]
        vc = f"{r['gain_vs_control']:+.2f}" if "gain_vs_control" in r else ""
        lines.append(f"| {r['key'][2]} ({r['group']}) | {r['round']} | {tuple(r['policy_action'])} | "
                     f"{tuple(r['alt_action'])} | {r['predicted_gain']:+.2f} | {r['realized_gain']:+.2f} "
                     f"[{ci[0]:+.2f}, {ci[1]:+.2f}] | {f(r['p_wilcoxon_holm'])} | {vc} |")
    return "\n".join(lines) + "\n"


def plot(rows, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    for grp, col in (("top", "#3b6ea8"), ("control", "#888")):
        rs = [r for r in rows if r["group"] == grp]
        if not rs:
            continue
        x = np.array([r["predicted_gain"] for r in rs])
        y = np.array([r["realized_gain"] for r in rs])
        lo = np.array([r["realized_gain_ci95"][0] for r in rs])
        hi = np.array([r["realized_gain_ci95"][1] for r in rs])
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", color=col, ms=4, lw=1, label=grp)
    lim = ax.get_xlim()
    ax.plot(lim, lim, ls="--", color="#bbb", lw=1)
    ax.axhline(0, color="#888", lw=1)
    ax.set(xlabel="Model-predicted gain (moves)", ylabel="Simulated gain, policy - alternative (moves)",
           title="Does the predicted improvement hold up?")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "extension_predicted_vs_realized.png", dpi=150)
    plt.close(fig)



def main(args):
    start_time = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model, args.model_arg)
    pairs = pair_episodes(load_metadata(args.episodes))
    # Start from the model's held-out scenarios when the model saved a split.
    scenario_keys = list(pairs)
    if args.scenario_keys == "model" and hasattr(model, "test_keys"):
        held_out_keys = set(model.test_keys)
        scenario_keys = [key for key in scenario_keys if key in held_out_keys]
    elif args.scenario_keys in ("split", "model"):
        _, scenario_keys = scenario_split(scenario_keys, args.test_fraction, args.split_seed)

    # A successful episode gives the actual number of moves left at each state.
    scenario_keys = [key for key in scenario_keys if pairs[key][IMPROVED]["found"]]
    rng = np.random.default_rng(args.seed)
    if args.max_episodes and len(scenario_keys) > args.max_episodes:
        sampled_indices = rng.choice(len(scenario_keys), args.max_episodes, replace=False)
        scenario_keys = [scenario_keys[index] for index in sorted(sampled_indices)]

    candidates = []
    mismatch_count = 0
    for scenario_key in scenario_keys:
        episode_path = pairs[scenario_key][IMPROVED]["path"]
        screened_candidates, skipped_count = screen_episode(
            episode_path, args.trials, args.per_episode, rng, model, args.action_set
        )
        candidates.extend(screened_candidates)
        mismatch_count += skipped_count
        print(f"  screened scenario {scenario_key[2]}: {len(screened_candidates)} states", flush=True)
    if mismatch_count:
        print(f"WARNING: {mismatch_count} replayed states did not match the stored snapshot and were skipped")
    if not candidates:
        raise SystemExit("no candidate states (replay mismatches? see warnings)")
    print(
        f"screened {len(candidates)} states from {len(scenario_keys)} episodes in {time.time()-start_time:.0f}s",
        flush=True,
    )

    # Keep the scores for every screened state, including ones we won't simulate.
    with open(out / "screened_states.csv", "w") as csv_file:
        csv_file.write("seed,grid_size,scenario_id,round,moves_so_far,observed_remaining,q_policy,q_alt,predicted_gain\n")
        for candidate in candidates:
            seed, grid_size, scenario_id = candidate["key"]
            csv_file.write(
                f"{seed},{grid_size},{scenario_id},{candidate['round']},"
                f"{candidate['moves_so_far']},{candidate['observed_remaining']},"
                f"{candidate['q_policy']:.3f},{candidate['q_alt']:.3f},{candidate['predicted_gain']:.3f}\n"
            )

    # Rank by predicted moves saved so the most promising states come first.
    ranked_indices = np.argsort([-candidate["predicted_gain"] for candidate in candidates])
    ranked_candidates = [candidates[index] for index in ranked_indices]
    top = [
        candidate for candidate in ranked_candidates
        if candidate["predicted_gain"] > args.min_gain
    ][:args.top_k]

    # Prefer controls with no predicted improvement. Fall back to low-gain states.
    control_pool = [candidate for candidate in ranked_candidates if candidate["predicted_gain"] <= 0]
    if len(control_pool) < args.controls:
        top_ids = {id(candidate) for candidate in top}
        lower_half = ranked_candidates[len(ranked_candidates) // 2:]
        control_pool = [candidate for candidate in lower_half if id(candidate) not in top_ids]

    controls = []
    if control_pool:
        control_count = min(args.controls, len(control_pool))
        control_indices = rng.choice(len(control_pool), control_count, replace=False)
        controls = [control_pool[index] for index in control_indices]

    for candidate in top:
        candidate["group"] = "top"
    for candidate in controls:
        candidate["group"] = "control"
    selected = top + controls
    print(f"verifying {len(top)} top + {len(controls)} control states x {args.reps} reps", flush=True)
    rows = verify(selected, args.reps, args.seed, args.lost_bot, args.max_rounds, args.jobs, not args.no_control)
    summary = summarize(candidates, rows, args)
    (out / "extension_results.json").write_text(json.dumps(dict(summary=summary, states=rows), indent=2, default=str))
    (out / "extension_summary.md").write_text(markdown(summary, rows))
    plot(rows, out)
    print((out / "extension_summary.md").read_text())
    print(f"done in {time.time()-start_time:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test whether predicted moves remaining can help choose better scan targets.", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=Path, default=Path(__file__).resolve().parent / "episodes")
    parser.add_argument("--model", required=True, help="builtin:path.npz or module:loader")
    parser.add_argument("--model-arg", default=None, help="argument passed to the loader (e.g. weights path)")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "extension")
    parser.add_argument("--trials", type=int, default=100, help="--trials used when the episodes were generated")
    parser.add_argument("--scenario-keys", choices=("model", "split", "all"), default="model",
                    help="which scenarios to screen: the model's held-out ones, a fresh split, or all")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=0, help="cap on screened episodes (0 = no cap)")
    parser.add_argument("--per-episode", type=int, default=30, help="states screened per episode")
    parser.add_argument("--action-set", choices=("candidates", "all"), default="candidates",
                    help="targets scored: the policy's own shortlist, or every open cell")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--controls", type=int, default=5)
    parser.add_argument("--min-gain", type=float, default=0.0)
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--lost-bot", choices=("belief", "true"), default="belief")
    parser.add_argument("--max-rounds", type=int, default=5000)
    parser.add_argument("--no-control", action="store_true", help="skip branch C (saves a third of the time)")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args())
