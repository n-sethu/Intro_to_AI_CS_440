"""Generate paired Type B search episodes from the Project 2 policies."""

import argparse
from collections import deque
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np

from Project2.bots import BaselineTypeBBot, ImprovedTypeBBot
from Project2.experiments_baseline import build_scenarios

N = 100
D = 50
ALPHA = 0.05
SEED = 440
OUTPUT_DIR = Path(__file__).resolve().parent / "episodes"
FEATURE_NAMES = (
    "belief_entropy", "max_belief", "top_5_belief_mass",
    "expected_manhattan_distance", "expected_shortest_path_distance",
    "shortest_path_distance_to_peak", "belief_at_bot", "neighbor_belief_mass",
    "bot_degree", "dead_end_belief_mass",
)


def shortest_path_distances(ship, start):
    """Return unnormalized BFS distances, with -1 for blocked cells."""
    distances = np.full(ship.grid.shape, -1, dtype=np.int32)
    distances[start] = 0
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        for neighbor in ship.get_open_neighbors(cell):
            if distances[neighbor] == -1:
                distances[neighbor] = distances[cell] + 1
                queue.append(neighbor)
    return distances


def spatial_snapshot(bot, distances, probabilities):
    state = np.zeros((4, *bot.ship.grid.shape), dtype=np.float32)
    state[0] = bot.ship.grid == 1
    rows, cols = bot.cells.T
    state[1, rows, cols] = probabilities
    state[2][bot.position] = 1.0
    state[3, rows, cols] = distances[rows, cols] / max(1, distances.max())
    return state


def tabular_snapshot(bot, distances, probabilities, dead_ends):
    rows, cols = bot.cells.T
    path_distances = distances[rows, cols]
    manhattan_distances = np.abs(bot.cells - bot.position).sum(axis=1)
    positive = probabilities[probabilities > 0]
    neighbors = bot.ship.get_open_neighbors(bot.position)
    # Use the nearest peak when several cells have equal maximum probability.
    peak = probabilities.max()
    top_count = min(5, probabilities.size)
    top_mass = np.partition(probabilities, probabilities.size - top_count)[-top_count:].sum()
    return np.array([
        -np.dot(positive, np.log(positive)),
        peak,
        top_mass,
        np.dot(probabilities, manhattan_distances),
        np.dot(probabilities, path_distances),
        path_distances[probabilities == peak].min(),
        probabilities[bot._cell_index[bot.position]],
        sum(probabilities[bot._cell_index[cell]] for cell in neighbors),
        len(neighbors),
        probabilities[dead_ends].sum(),
    ], dtype=np.float32)


def generate_episode(bot):
    """Record the initial state and each completed Project 2 search round."""
    states, features, move_counts, scan_counts = [], [], [], []
    dead_ends = np.array([
        len(bot.ship.get_open_neighbors(tuple(cell))) == 1 for cell in bot.cells
    ])
    status, error = "round_limit", ""

    # The extra iteration captures the state after the last allowed round.
    for round_index in range(len(bot.open_cells) + 2):
        probabilities = bot.probabilities
        distances = shortest_path_distances(bot.ship, bot.position)
        states.append(spatial_snapshot(bot, distances, probabilities))
        features.append(tabular_snapshot(bot, distances, probabilities, dead_ends))
        move_counts.append(bot.move_actions)
        scan_counts.append(bot.detector_actions)
        if bot.found:
            status = "found"
            break
        if round_index == len(bot.open_cells) + 1:
            break
        try:
            bot.step()
        except RuntimeError as exc:
            status, error = "error", str(exc)
            break

    moves = np.asarray(move_counts, dtype=np.int32)
    # NaN marks an unknown completion time for an unsuccessful episode.
    remaining = (moves[-1] - moves).astype(np.float32) if status == "found" else np.full(
        moves.shape, np.nan, dtype=np.float32
    )
    return dict(
        states=np.stack(states),
        tabular_features=np.stack(features),
        feature_names=np.asarray(FEATURE_NAMES),
        move_counts=moves,
        scan_counts=np.asarray(scan_counts, dtype=np.int32),
        moves_remaining=remaining,
        found=status == "found",
        status=status,
        error=error,
    )


def generate_episodes(D=D, n_trials=N, seed=SEED, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for scenario in build_scenarios(D=D, n_trials=n_trials, seed=seed):
        for bot_class in (BaselineTypeBBot, ImprovedTypeBBot):
            bot = bot_class(
                scenario.ship, scenario.start, scenario.lost_bot,
                ALPHA, rng=random.Random(scenario.bot_seed),
            )
            policy = bot_class.__name__
            episode = generate_episode(bot)
            path = output_dir / f"D{D}_seed{seed}_{scenario.scenario_id:04d}_{policy}.npz"
            with NamedTemporaryFile(dir=output_dir, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                try:
                    np.savez_compressed(
                        temporary, **episode,
                        scenario_id=scenario.scenario_id, seed=seed, grid_size=D,
                        layout_seed=scenario.layout_seed, bot_seed=scenario.bot_seed,
                        alpha=ALPHA, policy=policy, start=scenario.start,
                    )
                    temporary.flush()
                    temporary_path.replace(path)
                finally:
                    temporary_path.unlink(missing_ok=True)
            print(f"{path.name} ({episode['status']}, {len(episode['states'])} snapshots)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-size", type=int, default=D)
    parser.add_argument("--trials", type=int, default=N, help="Number of paired scenarios")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if args.grid_size < 2 or args.trials < 1:
        parser.error("grid size must be at least 2 and trials must be positive")
    generate_episodes(args.grid_size, args.trials, args.seed, args.output_dir)
