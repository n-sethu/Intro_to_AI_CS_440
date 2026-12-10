"""Interface to the remaining-moves regressor used by the extension.

The extension only needs ONE thing from the regression model:

    model.predict(states, features) -> np.ndarray of shape (N,)

where `states` is float32 (N, 4, D, D) (same layout as the episode .npz) and
`features` is float32 (N, 10) (the tabular_features columns, same order). The
return value is the predicted number of moves remaining under the improved
policy. A model that uses only one of the two inputs simply ignores the other.

Load it with   --model some.module:loader [--model-arg path/to/weights]
`loader(model_arg)` (or `loader()` without --model-arg) must return either an
object with that predict method or a plain function predict(states, features).

Until the regression model exists, `--model builtin:path.npz` uses the stand-in ridge
model below, trained with:
    python -m Project3.remaining_moves_model --episodes Project3/episodes --out Project3/results/ridge_model.npz
It is a quadratic ridge regression on the 10 tabular features, trained on the
improved policy's states from training scenarios only. The held-out scenario
keys are saved with it, so the extension can restrict itself to them.
"""

import argparse
import importlib
from pathlib import Path

import numpy as np

from .analysis_common import IMPROVED, load_episode, load_metadata, pair_episodes, ridge_fit, scenario_split


def _expand(F):
    F = np.asarray(F, np.float64)
    return np.hstack([F, F ** 2])


class RidgeRemainingMoves:
    def __init__(self, path):
        z = np.load(path)
        self.mu, self.sd, self.w = z["mu"], z["sd"], z["w"]
        self.test_keys = [tuple(k) for k in z["test_keys"]]

    def predict(self, states, features):
        Z = (_expand(features) - self.mu) / self.sd
        return np.maximum(0.0, self.w[0] + Z @ self.w[1:])


def load_model(spec, arg=None):
    if spec.startswith("builtin:"):
        return RidgeRemainingMoves(spec.split(":", 1)[1])
    mod, _, attr = spec.partition(":")
    obj = getattr(importlib.import_module(mod), attr or "load_model")
    obj = obj(arg) if arg is not None else obj()
    if hasattr(obj, "predict"):
        return obj
    if callable(obj):
        class _Wrap:
            predict = staticmethod(obj)
        return _Wrap()
    raise TypeError("model loader must return an object with predict(states, features) or a function")


def train(episode_dir, out, test_fraction=0.2, seed=0, lam=1.0):
    pairs = pair_episodes(load_metadata(episode_dir))
    train_keys, test_keys = scenario_split(pairs.keys(), test_fraction, seed)

    def collect(keys):
        F, y = [], []
        for k in keys:
            ep = load_episode(pairs[k][IMPROVED]["path"], ("tabular_features", "moves_remaining", "found"))
            if ep["found"]:
                F.append(ep["tabular_features"][:-1]); y.append(ep["moves_remaining"][:-1])
        return np.vstack(F), np.concatenate(y)

    Ftr, ytr = collect(train_keys)
    sc, w = ridge_fit(_expand(Ftr), ytr, lam)
    np.savez(out, mu=sc.mu, sd=sc.sd, w=w, test_keys=np.array(test_keys))
    m = RidgeRemainingMoves(out)
    Fte, yte = collect(test_keys)
    pred = m.predict(None, Fte)
    print(f"stand-in ridge: train states {len(ytr)}, test states {len(yte)}; "
          f"test MAE {np.abs(pred - yte).mean():.2f} vs mean-baseline MAE {np.abs(ytr.mean() - yte).mean():.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    train(a.episodes, a.out, a.test_fraction, a.seed)
