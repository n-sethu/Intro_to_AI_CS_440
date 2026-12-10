"""Extension: does the remaining-moves model find better actions for the improved bot?

Action. ImprovedTypeBBot.step() picks a target cell by rollouts, walks a shortest
path there (many moves) and scans. Its decision each round is therefore WHERE TO
SCAN NEXT. An alternative action is a different scan target.

Stage 1 - screen with the model (cheap)
  For states s from the improved policy's held-out episodes (each rebuilt by
  replaying its scenario and checked against the stored snapshot):
    * candidate targets = the cells the policy itself shortlists
      (bot._candidates: most likely cells + best information-per-move cells),
      plus the target it actually chose (its position in the next snapshot);
    * for target a at path distance d_a, the scan there has three outcomes:
      FOUND with probability p(a), PING, or NO_PING (probabilities from the
      belief and the detector model). The model scores
          Q(s, a) = d_a + P(ping) V(s_a,ping) + P(no ping) V(s_a,no ping)
      where V is the regressor's predicted moves remaining and s_a,o is the
      exact post-scan state (FOUND leaves 0 moves);
    * predicted gain = Q(s, policy target) - min over other targets of Q(s, a).

Stage 2 - verify by simulation (expensive)
  For the top-K states by predicted gain and K control states (predicted gain
  <= 0), run M paired repetitions. Each repetition draws one lost-bot location
  from the bot's current belief (so averages are expected moves from s) and one
  seed for the detector and planning RNGs, shared by all branches:
    P: the original policy from s
    A: walk to the alternative target and scan, then the original policy
    C: walk to the policy's recorded target and scan, then the original policy
  P - A answers the question as asked; C - A isolates the choice of target with
  identical mechanics; C - P checks the mechanics (should be ~0). Per-state
  Wilcoxon tests with Holm correction; runs hitting the round cap are reported.

Usage (from the repo root):
    python -m Project3.extension --episodes Project3/episodes --model builtin:Project3/results/ridge_model.npz \
        --out Project3/results/extension --top-k 10 --controls 5 --reps 100 --jobs 32

Cost: every simulated continuation runs the improved bot's rollout planner, so this
is the expensive step (about 6 s per continuation on a 20x20 ship, much more at
50x50). Runs = (top-k + controls) x reps x 3 branches; --no-control drops a third.
"""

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


# --------------------------------------------------------------------------
# Stage 1: screening
# --------------------------------------------------------------------------

def _snapshots(bot, dead_ends):
    from .generate_episodes import shortest_path_distances, spatial_snapshot, tabular_snapshot
    probs = bot.probabilities
    dist = shortest_path_distances(bot.ship, tuple(bot.position))
    return spatial_snapshot(bot, dist, probs), tabular_snapshot(bot, dist, probs, dead_ends)


def _post_scan_states(bot, a_idx, dead_ends):
    """Outcome probabilities and post-scan states for scanning at cell a_idx."""
    from Project2.bots import DetectorResult
    p = bot.probabilities
    p = p / p.sum()
    ping_log, no_log = bot._sensor_logs(int(a_idx))
    with np.errstate(over="ignore"):
        probs = {DetectorResult.PING: float(p @ np.exp(ping_log)),
                 DetectorResult.NO_PING: float(p @ np.exp(no_log))}
    out = []
    for res, pr in probs.items():
        if pr <= 1e-12:
            continue
        b = P2.clone(bot)
        b.position = tuple(int(x) for x in bot.cells[a_idx])
        b.update_knowledge(res)
        s, f = _snapshots(b, dead_ends)
        out.append((pr, s, f))
    return float(p[a_idx]), out


def screen_episode(path, n_trials, per_episode, rng, model, action_set="candidates"):
    """Rebuild sampled states of one improved-policy episode and score candidate targets."""
    ep = load_episode(path)
    T = len(ep["move_counts"])
    last = T - 1 if ep["found"] else T
    ok = list(range(0, last - 1))  # need the next snapshot to know the chosen target
    if not ok:
        return [], 0
    chosen = sorted(rng.choice(ok, size=min(per_episode, len(ok)), replace=False).tolist())
    sc = P2.get_scenario(ep["grid_size"], n_trials, ep["seed"], ep["scenario_id"])
    if (int(sc.layout_seed), int(sc.bot_seed)) != (int(ep["layout_seed"]), int(ep["bot_seed"])):
        raise P2.AdapterError(f"scenario {ep['scenario_id']} does not match the episode's seeds")
    alpha = float(ep["alpha"])
    dead_ends = None
    out, mismatches = [], 0
    for t in chosen:
        # Rebuilt from the snapshot (see p2_adapter.bot_from_snapshot for why not replayed).
        bot = P2.bot_from_snapshot(IMPROVED, sc, alpha, ep["states"][t],
                                   ep["move_counts"][t], ep["scan_counts"][t])
        if dead_ends is None:
            dead_ends = np.array([len(bot.ship.get_open_neighbors(tuple(c))) == 1 for c in bot.cells])
        nxt = ep["states"][t + 1][2]
        target = tuple(int(x) for x in np.unravel_index(np.argmax(nxt), nxt.shape))
        k_pi = bot._cell_index[target]
        current = bot._cell_index[tuple(bot.position)]
        if action_set == "all":
            idx = np.arange(len(bot.cells))
        else:
            idx = np.asarray(bot._candidates(current))
        idx = np.unique(np.append(idx, k_pi))
        if idx.size < 2:
            continue
        dist = P2.path_distances(bot)
        weights, S, F = [], [], []
        owners = []
        for j, a in enumerate(idx):
            _, outs = _post_scan_states(bot, a, dead_ends)
            for pr, s_, f_ in outs:
                weights.append(pr); S.append(s_); F.append(f_); owners.append(j)
        V = np.asarray(model.predict(np.stack(S), np.stack(F)), float).ravel()
        q = dist[idx].astype(float)
        np.add.at(q, owners, np.asarray(weights) * V)
        j_pi = int(np.flatnonzero(idx == k_pi)[0])
        alt = [j for j in range(idx.size) if j != j_pi]
        j_best = min(alt, key=lambda j: q[j])
        out.append(dict(
            key=(int(ep["seed"]), int(ep["grid_size"]), int(ep["scenario_id"])),
            round=int(t), moves_so_far=int(ep["move_counts"][t]),
            observed_remaining=float(ep["moves_remaining"][t]),
            policy_action=target, alt_action=tuple(int(x) for x in bot.cells[idx[j_best]]),
            n_actions=int(idx.size), q_policy=float(q[j_pi]), q_alt=float(q[j_best]),
            dist_policy=int(dist[k_pi]), dist_alt=int(dist[idx[j_best]]),
            predicted_gain=float(q[j_pi] - q[j_best]),
            bot=P2.clone(bot, share_caches=False)))
    return out, mismatches


# --------------------------------------------------------------------------
# Stage 2: paired simulation
# --------------------------------------------------------------------------

def simulate_candidate(args):
    cand, reps, seed, lost_mode, max_rounds, control = args
    bot0 = cand["bot"]
    m0 = bot0.move_actions
    rng = np.random.default_rng(seed)
    p = np.asarray(bot0.probabilities, float)
    p = p / p.sum()
    true_lost = P2.get_lost_bot(bot0)
    branches = ("P", "A", "C") if control else ("P", "A")
    res = {k: [] for k in branches}
    capped = {k: 0 for k in branches}
    for _ in range(reps):
        lost = tuple(int(x) for x in bot0.cells[rng.choice(len(p), p=p)]) if lost_mode == "belief" else true_lost
        rseed = int(rng.integers(2 ** 31))
        for branch in branches:
            b = P2.clone(bot0)
            P2.set_lost_bot(b, lost)
            P2.reseed(b, rseed)
            if branch == "A":
                P2.force_action(b, cand["alt_action"])
            elif branch == "C":
                P2.force_action(b, cand["policy_action"])
            P2.run_policy(b, max_rounds)
            capped[branch] += int(not b.found)
            res[branch].append(b.move_actions - m0)
    return {k: np.array(v, float) for k, v in res.items()}, capped


def verify(selected, reps, seed, lost_mode, max_rounds, jobs, control=True):
    args = [(c, reps, seed * 1_000_003 + i, lost_mode, max_rounds, control) for i, c in enumerate(selected)]
    if jobs > 1:
        with Pool(jobs) as pool:
            outs = pool.map(simulate_candidate, args)
    else:
        outs = [simulate_candidate(a) for a in args]
    rows = []
    for c, (sims, capped) in zip(selected, outs):
        d = sims["P"] - sims["A"]  # positive: alternative needs fewer moves
        row = dict(
            key=list(c["key"]), round=c["round"], moves_so_far=c["moves_so_far"], group=c["group"],
            policy_action=list(c["policy_action"]), alt_action=list(c["alt_action"]),
            dist_policy=c["dist_policy"], dist_alt=c["dist_alt"], n_actions=c["n_actions"],
            predicted_gain=c["predicted_gain"], q_policy=c["q_policy"], q_alt=c["q_alt"],
            mean_moves_policy=float(sims["P"].mean()), mean_moves_alt=float(sims["A"].mean()),
            realized_gain=float(d.mean()), realized_gain_ci95=_ci(d),
            p_t=paired_t_test(d)["p"], p_wilcoxon=wilcoxon_signed_rank(d)["p"],
            capped=capped,
        )
        if "C" in sims:
            dc = sims["C"] - sims["A"]
            row.update(mean_moves_control=float(sims["C"].mean()), gain_vs_control=float(dc.mean()),
                       gain_vs_control_ci95=_ci(dc), p_wilcoxon_vs_control=wilcoxon_signed_rank(dc)["p"],
                       control_minus_policy=float((sims["C"] - sims["P"]).mean()))
        rows.append(row)
    for k in ("p_wilcoxon", "p_wilcoxon_vs_control"):
        if rows and k in rows[0]:
            for r, a in zip(rows, holm([r[k] for r in rows])):
                r[k + "_holm"] = float(a)
    return rows


def _ci(d):
    se = d.std(ddof=1) / math.sqrt(d.size) if d.size > 1 else float("nan")
    return [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)]


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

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

    pg = [r["predicted_gain"] for r in rows]; rg = [r["realized_gain"] for r in rows]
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
        x = np.array([r["predicted_gain"] for r in rs]); y = np.array([r["realized_gain"] for r in rs])
        lo = np.array([r["realized_gain_ci95"][0] for r in rs]); hi = np.array([r["realized_gain_ci95"][1] for r in rs])
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", color=col, ms=4, lw=1, label=grp)
    lim = ax.get_xlim()
    ax.plot(lim, lim, ls="--", color="#bbb", lw=1)
    ax.axhline(0, color="#888", lw=1)
    ax.set(xlabel="Model-predicted gain (moves)", ylabel="Simulated gain, policy - alternative (moves)",
           title="Does the predicted improvement hold up?")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(Path(out_dir) / "extension_predicted_vs_realized.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------

def main(args):
    t0 = time.time()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model, args.model_arg)
    pairs = pair_episodes(load_metadata(args.episodes))
    keys = list(pairs)
    if args.scenario_keys == "model" and hasattr(model, "test_keys"):
        keys = [k for k in keys if k in set(model.test_keys)]
    elif args.scenario_keys in ("split", "model"):  # model without its own split -> fresh split
        _, keys = scenario_split(keys, args.test_fraction, args.split_seed)
    keys = [k for k in keys if pairs[k][IMPROVED]["found"]]
    rng = np.random.default_rng(args.seed)
    if args.max_episodes and len(keys) > args.max_episodes:
        keys = [keys[i] for i in sorted(rng.choice(len(keys), args.max_episodes, replace=False))]

    cands, mism = [], 0
    for k in keys:
        c, m = screen_episode(pairs[k][IMPROVED]["path"], args.trials, args.per_episode, rng,
                              model, args.action_set)
        cands += c; mism += m
        print(f"  screened scenario {k[2]}: {len(c)} states", flush=True)
    if mism:
        print(f"WARNING: {mism} replayed states did not match the stored snapshot and were skipped")
    if not cands:
        raise SystemExit("no candidate states (replay mismatches? see warnings)")
    print(f"screened {len(cands)} states from {len(keys)} episodes in {time.time()-t0:.0f}s", flush=True)

    with open(out / "screened_states.csv", "w") as f:
        f.write("seed,grid_size,scenario_id,round,moves_so_far,observed_remaining,q_policy,q_alt,predicted_gain\n")
        for c in cands:
            f.write(",".join(map(str, (*c["key"], c["round"], c["moves_so_far"], c["observed_remaining"],
                                       f"{c['q_policy']:.3f}", f"{c['q_alt']:.3f}", f"{c['predicted_gain']:.3f}"))) + "\n")

    order = np.argsort([-c["predicted_gain"] for c in cands])
    top = [cands[i] for i in order if cands[i]["predicted_gain"] > args.min_gain][: args.top_k]
    # Controls: states where the model sees no gain; if there are none, the
    # lower half of predicted gains (excluding the top states).
    rest = [cands[i] for i in order if cands[i]["predicted_gain"] <= 0]
    if len(rest) < args.controls:
        top_ids = {id(c) for c in top}
        rest = [cands[i] for i in order[len(order) // 2:] if id(cands[i]) not in top_ids]
    ctl = [rest[i] for i in rng.choice(len(rest), min(args.controls, len(rest)), replace=False)] if rest else []
    for c in top: c["group"] = "top"
    for c in ctl: c["group"] = "control"
    selected = top + ctl
    print(f"verifying {len(top)} top + {len(ctl)} control states x {args.reps} reps", flush=True)
    rows = verify(selected, args.reps, args.seed, args.lost_bot, args.max_rounds, args.jobs, not args.no_control)
    s = summarize(cands, rows, args)
    (out / "extension_results.json").write_text(json.dumps(dict(summary=s, states=rows), indent=2, default=str))
    (out / "extension_summary.md").write_text(markdown(s, rows))
    plot(rows, out)
    print((out / "extension_summary.md").read_text())
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, default=Path(__file__).resolve().parent / "episodes")
    ap.add_argument("--model", required=True, help="builtin:path.npz or module:loader")
    ap.add_argument("--model-arg", default=None, help="argument passed to the loader (e.g. weights path)")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "extension")
    ap.add_argument("--trials", type=int, default=100, help="--trials used when the episodes were generated")
    ap.add_argument("--scenario-keys", choices=("model", "split", "all"), default="model",
                    help="which scenarios to screen: the model's held-out ones, a fresh split, or all")
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--max-episodes", type=int, default=0, help="cap on screened episodes (0 = no cap)")
    ap.add_argument("--per-episode", type=int, default=30, help="states screened per episode")
    ap.add_argument("--action-set", choices=("candidates", "all"), default="candidates",
                    help="targets scored: the policy's own shortlist, or every open cell")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--controls", type=int, default=5)
    ap.add_argument("--min-gain", type=float, default=0.0)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--lost-bot", choices=("belief", "true"), default="belief")
    ap.add_argument("--max-rounds", type=int, default=5000)
    ap.add_argument("--no-control", action="store_true", help="skip branch C (saves a third of the time)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
