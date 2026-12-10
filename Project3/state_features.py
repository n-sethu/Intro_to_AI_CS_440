"""Low-dimensional representations of a single search state.

A raw state is a 4 x D x D tensor (D = 50 gives 10,000 numbers):
    channel 0: ship.grid == 1 (layout)
    channel 1: belief P(lost bot in cell)
    channel 2: one-hot searching-bot position
    channel 3: shortest-path distance from the bot, divided by its maximum

Pixels are not comparable across states: every scenario has a different
layout, so "cell (12, 30)" means nothing from one ship to the next. The
representations below are therefore defined *relative to the searching bot*
and summarize how belief mass is arranged around it, which is what a search
policy acts on:

  * tabular (10)   : Nikhil's features, shared with the regression model.
  * distance bands : belief mass at shortest-path distance 1-2, 3-4, 5-8, 9-16,
                     17-32 and >32 from the bot (a radial profile of the belief
                     that is invariant to the layout and to rotations).
  * coverage       : fraction of open cells already ruled out (belief exactly
                     0, i.e. visited), fraction of the bot's radius-3
                     neighbourhood already ruled out (is the bot searching new
                     territory or retracing?), effective support size
                     exp(H)/n_open, distance from the bot to the belief
                     centroid, belief spread (std of position under the belief).
  * egocentric map : a (2R+1) x (2R+1) crop of the belief (relative to a
                     uniform belief, log1p-scaled) centred on the bot; reduced
                     with PCA when used as classifier input.
  * progress       : moves and detector scans made so far. Kept separate because
                     it is a confound (the baseline simply runs longer), not a
                     property of a single state's structure.
"""

import numpy as np

TABULAR_NAMES = (
    "belief_entropy", "max_belief", "top_5_belief_mass",
    "expected_manhattan_distance", "expected_shortest_path_distance",
    "shortest_path_distance_to_peak", "belief_at_bot", "neighbor_belief_mass",
    "bot_degree", "dead_end_belief_mass",
)
BAND_EDGES = (1, 3, 5, 9, 17, 33)  # band k covers [edge_k, edge_{k+1})
BAND_NAMES = ("mass_dist_1_2", "mass_dist_3_4", "mass_dist_5_8",
              "mass_dist_9_16", "mass_dist_17_32", "mass_dist_33_plus")
COVERAGE_NAMES = ("frac_ruled_out", "frac_ruled_out_within_3", "effective_support",
                  "dist_to_belief_centroid", "belief_spread")
STRUCTURAL_NAMES = TABULAR_NAMES + BAND_NAMES + COVERAGE_NAMES
PROGRESS_NAMES = ("moves_so_far", "scans_so_far")
EGO_RADIUS = 7


def open_mask_and_bot(state):
    bot = np.unravel_index(np.argmax(state[2]), state[2].shape)
    ch0 = state[0] > 0.5
    open_mask = ch0 if ch0[bot] else ~ch0  # the bot always stands on an open cell
    return open_mask, bot


def bfs_distances(open_mask, start):
    """Vectorized BFS over the open cells; -1 for unreachable/blocked cells."""
    dist = np.full(open_mask.shape, -1, dtype=np.int32)
    dist[start] = 0
    frontier = np.zeros_like(open_mask)
    frontier[start] = True
    visited = frontier.copy()
    d = 0
    while frontier.any():
        d += 1
        nxt = np.zeros_like(frontier)
        nxt[1:] |= frontier[:-1]; nxt[:-1] |= frontier[1:]
        nxt[:, 1:] |= frontier[:, :-1]; nxt[:, :-1] |= frontier[:, 1:]
        nxt &= open_mask & ~visited
        dist[nxt] = d
        visited |= nxt
        frontier = nxt
    return dist


def structural_features(state, tabular):
    open_mask, bot = open_mask_and_bot(state)
    p = np.where(open_mask, state[1], 0.0).astype(np.float64)
    total = p.sum()
    p = p / total if total > 0 else p
    dist = bfs_distances(open_mask, bot)
    reach = dist >= 0
    bands = [p[reach & (dist >= lo) & (dist < hi)].sum()
             for lo, hi in zip(BAND_EDGES, BAND_EDGES[1:] + (10 ** 9,))]
    n_open = open_mask.sum()
    ruled_out = open_mask & (p <= 0)
    near = reach & (dist <= 3) & (dist > 0)
    pos = p[p > 0]
    entropy = -(pos * np.log(pos)).sum()
    rr, cc = np.nonzero(open_mask)
    w = p[rr, cc]
    cr, ccc = (w * rr).sum(), (w * cc).sum()
    spread = np.sqrt((w * ((rr - cr) ** 2 + (cc - ccc) ** 2)).sum())
    coverage = [ruled_out.sum() / n_open,
                (ruled_out & near).sum() / max(1, near.sum()),
                np.exp(entropy) / n_open,
                np.hypot(bot[0] - cr, bot[1] - ccc),
                spread]
    return np.concatenate([np.asarray(tabular, np.float64), bands, coverage])


def egocentric_belief(state, radius=EGO_RADIUS):
    """Belief crop centred on the bot, relative to uniform, log1p-scaled.
    Cells outside the ship or blocked are 0 (same as 'no extra belief')."""
    open_mask, bot = open_mask_and_bot(state)
    p = np.where(open_mask, state[1], 0.0) * open_mask.sum()
    D = p.shape[0]
    padded = np.zeros((D + 2 * radius, D + 2 * radius))
    padded[radius:radius + D, radius:radius + D] = p
    crop = padded[bot[0]:bot[0] + 2 * radius + 1, bot[1]:bot[1] + 2 * radius + 1]
    return np.log1p(crop).ravel()


# --------------------------------------------------------------------------
# Phase alignment
# --------------------------------------------------------------------------
# The two policies are recorded at different points of their round:
#   Baseline.step(): scan at x_t, update belief, walk to the argmax cell x_{t+1}
#       -> snapshot t+1 = (belief after scanning at x_t, position x_{t+1}), not yet scanned there
#   Improved.step(): walk to the chosen target x_{t+1}, scan there, update belief
#       -> snapshot t+1 = (belief after scanning at x_{t+1}, position x_{t+1})
# So belief_at_bot is ~0 for every Improved snapshot and equals the maximum for every
# Baseline snapshot: a recording artifact, not a behavioural difference.
# The "decision" alignment compares both policies at the same moment: right after a
# scan at the current position, just before choosing where to go next. For Baseline
# that is belief from snapshot t+1 combined with position from snapshot t.

def decision_state_baseline(state_t, state_next):
    s = state_t.copy()
    s[1] = state_next[1]
    return s


def tabular_from_state(state):
    """Recompute generate_episodes' 10 tabular features from a 4xDxD state."""
    open_mask, bot = open_mask_and_bot(state)
    p = np.where(open_mask, state[1], 0.0).astype(np.float64)
    p = p / p.sum()
    dist = bfs_distances(open_mask, bot)
    rr, cc = np.nonzero(open_mask)
    probs = p[rr, cc]
    path = dist[rr, cc]
    manhattan = np.abs(rr - bot[0]) + np.abs(cc - bot[1])
    pos = probs[probs > 0]
    peak = probs.max()
    top = np.sort(probs)[-5:].sum()
    nbrs = [(bot[0] + dr, bot[1] + dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    nbrs = [n for n in nbrs if 0 <= n[0] < p.shape[0] and 0 <= n[1] < p.shape[1] and open_mask[n]]
    padded = np.pad(open_mask, 1).astype(int)
    degree = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:])
    dead = open_mask & (degree == 1)
    return np.array([
        -(pos * np.log(pos)).sum(), peak, top, (probs * manhattan).sum(), (probs * path).sum(),
        path[probs == peak].min(), p[bot], sum(p[n] for n in nbrs), len(nbrs), p[dead].sum(),
    ])
