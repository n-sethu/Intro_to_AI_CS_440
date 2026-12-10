"""Thin layer between the extension experiment and the Project 2 bot classes.

Written against Project2/bots.py as submitted:
  * LocatorBot.move(cell) only changes position and move_actions. Only a scan
    (ping) can find the lost bot or rule a cell out.
  * The lost bot is bot._lost_bot; the detector RNG is bot.rng (random.Random).
  * BaselineTypeBBot.step(): scan, update, walk to the most likely cell.
    ImprovedTypeBBot.step(): choose a target by rollouts (bot.planning_rng),
    walk there, scan, update.
  * bot.probabilities is a read-only property exp(bot.log_belief).
An "action" of the improved policy is therefore the choice of its next scan
location (target cell): walk a shortest path there, then scan.
"""

import copy
import random
from collections import OrderedDict, deque
from functools import lru_cache

import numpy as np


class AdapterError(RuntimeError):
    pass


def bot_classes():
    from Project2.bots import BaselineTypeBBot, ImprovedTypeBBot
    return {"BaselineTypeBBot": BaselineTypeBBot, "ImprovedTypeBBot": ImprovedTypeBBot}


@lru_cache(maxsize=4)
def _scenarios(D, n_trials, seed):
    from Project2.experiments_baseline import build_scenarios
    return {s.scenario_id: s for s in build_scenarios(D=D, n_trials=n_trials, seed=seed)}


def get_scenario(D, n_trials, seed, scenario_id):
    # build_scenarios draws scenarios sequentially, so any n_trials > scenario_id
    # reproduces the same scenario.
    n = max(int(n_trials), int(scenario_id) + 1)
    return _scenarios(int(D), n, int(seed))[int(scenario_id)]


def make_bot(policy, scenario, alpha):
    cls = bot_classes()[policy]
    return cls(scenario.ship, scenario.start, scenario.lost_bot, alpha,
               rng=random.Random(scenario.bot_seed))


_SHARED = ("ship", "_geometry")
_CACHES = ("_sensor_cache", "_distance_cache")


def clone(bot, share_caches=True):
    """Deep copy sharing the ship and geometry. The distance and sensor caches are
    pure functions of a cell, so clones in one process can share them; pass
    share_caches=False for a light copy to send to another process."""
    memo = {id(getattr(bot, a)): getattr(bot, a) for a in _SHARED if hasattr(bot, a)}
    saved = {}
    for a in _CACHES:
        if hasattr(bot, a):
            if share_caches:
                memo[id(getattr(bot, a))] = getattr(bot, a)
            else:
                saved[a] = getattr(bot, a)
                setattr(bot, a, OrderedDict())
    try:
        return copy.deepcopy(bot, memo=memo)
    finally:
        for a, v in saved.items():
            setattr(bot, a, v)


def reseed(bot, seed):
    """Same detector and planning randomness in every branch of a repetition."""
    bot.rng = random.Random(seed)
    if hasattr(bot, "planning_rng"):
        bot.planning_rng = np.random.default_rng(seed)


def get_lost_bot(bot):
    return tuple(int(x) for x in bot._lost_bot)


def set_lost_bot(bot, cell):
    bot._lost_bot = tuple(int(c) for c in cell)
    bot.found = False


def _bfs(bot):
    start = tuple(bot.position)
    parent = {start: None}
    dist = {start: 0}
    q = deque([start])
    while q:
        cell = q.popleft()
        for n in bot.ship.get_open_neighbors(cell):
            n = tuple(n)
            if n not in parent:
                parent[n] = cell
                dist[n] = dist[cell] + 1
                q.append(n)
    return parent, dist


def path_distances(bot):
    """BFS distance (moves) from the bot to every open cell, indexed like bot.cells."""
    _, dist = _bfs(bot)
    return np.array([dist.get(tuple(map(int, c)), -1) for c in bot.cells])


def shortest_path(bot, target):
    """Deterministic shortest path from the bot's position to target (inclusive)."""
    target = tuple(int(c) for c in target)
    parent, _ = _bfs(bot)
    if target not in parent:
        raise AdapterError(f"{target} unreachable from {bot.position}")
    path = []
    while target is not None:
        path.append(target)
        target = parent[target]
    return path[::-1]


def force_action(bot, target):
    """One improved-policy round with a chosen target: walk there, then scan."""
    for cell in shortest_path(bot, target)[1:]:
        bot.move(cell)
    bot.update_knowledge(bot.ping())
    return bot.found


def bot_from_snapshot(policy, scenario, alpha, state, move_actions, detector_actions):
    """Rebuild a bot at a recorded state directly from its snapshot.

    Replaying ImprovedTypeBBot from the scenario seed is not reproducible across
    machines: its rollout planner's choices depend on floating-point tie-breaking
    (argpartition / BLAS), so a replay drifts from the recorded episode after one
    or two rounds. Everything that defines the search state is in the snapshot:
    position (channel 2) and belief (channel 1); the RNGs are reseeded for every
    simulated branch anyway. Probabilities are stored as float32, so the rebuilt
    belief matches to ~1e-7 relative error."""
    bot = make_bot(policy, scenario, alpha)
    pos = np.unravel_index(np.argmax(state[2]), state[2].shape)
    bot.position = (int(pos[0]), int(pos[1]))
    rows, cols = bot.cells.T
    p = state[1, rows, cols].astype(np.float64)
    with np.errstate(divide="ignore"):
        lb = np.log(p / p.sum())
    bot.log_belief = lb
    bot.move_actions = int(move_actions)
    bot.detector_actions = int(detector_actions)
    bot.found = False
    return bot


def state_matches(bot, stored_state, atol=1e-5):
    pos = np.unravel_index(np.argmax(stored_state[2]), stored_state[2].shape)
    if tuple(int(x) for x in pos) != tuple(int(x) for x in bot.position):
        return False
    rows, cols = bot.cells.T
    return bool(np.allclose(stored_state[1, rows, cols], bot.probabilities, atol=atol))


def run_policy(bot, max_rounds):
    r = 0
    while not bot.found and r < max_rounds:
        bot.step()
        r += 1
    return r
