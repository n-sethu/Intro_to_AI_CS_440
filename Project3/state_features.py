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
    layout_channel = state[0] > 0.5
    # Use the bot's cell to tell which value means open in this snapshot.
    open_mask = layout_channel if layout_channel[bot] else ~layout_channel  # the bot always stands on an open cell
    return open_mask, bot


def bfs_distances(open_mask, start):
    distances = np.full(open_mask.shape, -1, dtype=np.int32)
    distances[start] = 0
    frontier = np.zeros_like(open_mask)
    frontier[start] = True
    visited = frontier.copy()
    distance = 0
    while frontier.any():
        distance += 1
        next_frontier = np.zeros_like(frontier)
        # Shift the frontier in all four directions to reach its neighbors.
        next_frontier[1:] |= frontier[:-1]
        next_frontier[:-1] |= frontier[1:]
        next_frontier[:, 1:] |= frontier[:, :-1]
        next_frontier[:, :-1] |= frontier[:, 1:]
        next_frontier &= open_mask & ~visited
        distances[next_frontier] = distance
        visited |= next_frontier
        frontier = next_frontier
    return distances


def structural_features(state, tabular):
    open_mask, bot = open_mask_and_bot(state)
    belief = np.where(open_mask, state[1], 0.0).astype(np.float64)
    total = belief.sum()
    belief = belief / total if total > 0 else belief
    distances = bfs_distances(open_mask, bot)
    reachable = distances >= 0
    # Add up the belief in each band of walking distances.
    bands = [belief[reachable & (distances >= lo) & (distances < hi)].sum()
             for lo, hi in zip(BAND_EDGES, BAND_EDGES[1:] + (10 ** 9,))]
    n_open = open_mask.sum()
    # A zero belief on an open cell means the search has ruled it out.
    ruled_out = open_mask & (belief <= 0)
    near = reachable & (distances <= 3) & (distances > 0)
    positive_belief = belief[belief > 0]
    entropy = -(positive_belief * np.log(positive_belief)).sum()
    open_rows, open_columns = np.nonzero(open_mask)
    cell_belief = belief[open_rows, open_columns]
    centroid_row, centroid_column = (cell_belief * open_rows).sum(), (cell_belief * open_columns).sum()
    spread = np.sqrt((cell_belief * ((open_rows - centroid_row) ** 2 + (open_columns - centroid_column) ** 2)).sum())
    coverage = [ruled_out.sum() / n_open,
                (ruled_out & near).sum() / max(1, near.sum()),
                np.exp(entropy) / n_open,
                np.hypot(bot[0] - centroid_row, bot[1] - centroid_column),
                spread]
    return np.concatenate([np.asarray(tabular, np.float64), bands, coverage])


def egocentric_belief(state, radius=EGO_RADIUS):
    # Compare each cell with uniform belief before cropping around the bot.
    open_mask, bot = open_mask_and_bot(state)
    relative_belief = np.where(open_mask, state[1], 0.0) * open_mask.sum()
    grid_size = relative_belief.shape[0]
    padded = np.zeros((grid_size + 2 * radius, grid_size + 2 * radius))
    # Pad the map so a bot near the wall still gets a full crop.
    padded[radius:radius + grid_size, radius:radius + grid_size] = relative_belief
    crop = padded[bot[0]:bot[0] + 2 * radius + 1, bot[1]:bot[1] + 2 * radius + 1]
    return np.log1p(crop).ravel()


def decision_state_baseline(state_t, state_next):
    # The baseline scans before moving. Keep its old position and use the updated belief.
    decision_state = state_t.copy()
    decision_state[1] = state_next[1]
    return decision_state


def tabular_from_state(state):
    open_mask, bot = open_mask_and_bot(state)
    belief = np.where(open_mask, state[1], 0.0).astype(np.float64)
    belief = belief / belief.sum()
    distances = bfs_distances(open_mask, bot)
    open_rows, open_columns = np.nonzero(open_mask)
    probs = belief[open_rows, open_columns]
    path_distances = distances[open_rows, open_columns]
    manhattan = np.abs(open_rows - bot[0]) + np.abs(open_columns - bot[1])
    positive_belief = probs[probs > 0]
    peak = probs.max()
    top_five_mass = np.sort(probs)[-5:].sum()
    neighbors = [(bot[0] + dr, bot[1] + dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    neighbors = [n for n in neighbors if 0 <= n[0] < belief.shape[0] and 0 <= n[1] < belief.shape[1] and open_mask[n]]
    padded = np.pad(open_mask, 1).astype(int)
    degree = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:])
    # A dead end is an open cell with exactly one open neighbor.
    dead_ends = open_mask & (degree == 1)
    return np.array([
        -(positive_belief * np.log(positive_belief)).sum(), peak, top_five_mass, (probs * manhattan).sum(), (probs * path_distances).sum(),
        path_distances[probs == peak].min(), belief[bot], sum(belief[n] for n in neighbors), len(neighbors), belief[dead_ends].sum(),
    ])
