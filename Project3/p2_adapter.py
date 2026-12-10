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
    # Share the ship and geometry. Worker copies can leave out the caches.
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
    # Save the previous cell as we explore so we can trace the route back.
    parents = {start: None}
    distances = {start: 0}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        for neighbor in bot.ship.get_open_neighbors(cell):
            neighbor = tuple(neighbor)
            if neighbor not in parents:
                parents[neighbor] = cell
                distances[neighbor] = distances[cell] + 1
                queue.append(neighbor)
    return parents, distances


def path_distances(bot):
    _, distances = _bfs(bot)
    return np.array([distances.get(tuple(map(int, cell)), -1) for cell in bot.cells])


def shortest_path(bot, target):
    target = tuple(int(c) for c in target)
    parents, _ = _bfs(bot)
    if target not in parents:
        raise AdapterError(f"{target} unreachable from {bot.position}")
    # Follow the parents back to the start, then reverse the walk.
    path = []
    while target is not None:
        path.append(target)
        target = parents[target]
    return path[::-1]


def force_action(bot, target):
    for cell in shortest_path(bot, target)[1:]:
        bot.move(cell)
    bot.update_knowledge(bot.ping())
    return bot.found


def bot_from_snapshot(policy, scenario, alpha, state, move_actions, detector_actions):
    # Restore the saved belief and position directly. Replaying can drift when scores tie.
    bot = make_bot(policy, scenario, alpha)
    pos = np.unravel_index(np.argmax(state[2]), state[2].shape)
    bot.position = (int(pos[0]), int(pos[1]))
    rows, cols = bot.cells.T
    p = state[1, rows, cols].astype(np.float64)
    # Convert the saved probabilities to the log beliefs used by Project 2.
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
    round_count = 0
    while not bot.found and round_count < max_rounds:
        bot.step()
        round_count += 1
    return round_count
