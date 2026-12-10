import argparse
import importlib
from pathlib import Path

import numpy as np

from .analysis_common import IMPROVED, load_episode, load_metadata, pair_episodes, ridge_fit, scenario_split


def _expand(features):
    features = np.asarray(features, np.float64)
    # Squared features let the fit curve while keeping one weight per column.
    return np.hstack([features, features ** 2])


class RidgeRemainingMoves:
    def __init__(self, path):
        with np.load(path) as saved_model:
            self.mu = saved_model["mu"]
            self.sd = saved_model["sd"]
            self.w = saved_model["w"]
            self.test_keys = [tuple(key) for key in saved_model["test_keys"]]

    def predict(self, states, features):
        scaled_features = (_expand(features) - self.mu) / self.sd
        return np.maximum(0.0, self.w[0] + scaled_features @ self.w[1:])


def load_model(spec, arg=None):
    # Custom loaders return a callable or an object with predict(states, features).
    if spec.startswith("builtin:"):
        return RidgeRemainingMoves(spec.split(":", 1)[1])
    module_name, _, loader_name = spec.partition(":")
    loaded_model = getattr(importlib.import_module(module_name), loader_name or "load_model")
    loaded_model = loaded_model(arg) if arg is not None else loaded_model()
    if hasattr(loaded_model, "predict"):
        return loaded_model
    if callable(loaded_model):
        class _Wrap:
            predict = staticmethod(loaded_model)
        return _Wrap()
    raise TypeError("model loader must return an object with predict(states, features) or a function")


def train(episode_dir, out, test_fraction=0.2, seed=0, lam=1.0):
    pairs = pair_episodes(load_metadata(episode_dir))
    # Split by scenario before collecting the feature rows.
    train_keys, test_keys = scenario_split(pairs.keys(), test_fraction, seed)

    def collect(keys):
        feature_batches, target_batches = [], []
        for key in keys:
            episode = load_episode(pairs[key][IMPROVED]["path"], ("tabular_features", "moves_remaining", "found"))
            # Only completed searches have a known target. Skip the final state.
            if episode["found"]:
                # Each feature row lines up with a remaining-move count from the same state.
                feature_batches.append(episode["tabular_features"][:-1])
                target_batches.append(episode["moves_remaining"][:-1])
        return np.vstack(feature_batches), np.concatenate(target_batches)

    train_features, train_targets = collect(train_keys)
    # Fit the scale and ridge weights using the training states.
    scaler, weights = ridge_fit(_expand(train_features), train_targets, lam)
    # Save the held-out scenario keys so the extension can use the same split.
    np.savez(out, mu=scaler.mu, sd=scaler.sd, w=weights, test_keys=np.array(test_keys))
    model = RidgeRemainingMoves(out)
    test_features, test_targets = collect(test_keys)
    predictions = model.predict(None, test_features)
    model_mae = np.abs(predictions - test_targets).mean()
    # The baseline gives every test state the average target from training.
    baseline_mae = np.abs(train_targets.mean() - test_targets).mean()
    print(f"stand-in ridge: train states {len(train_targets)}, test states {len(test_targets)}; "
          f"test MAE {model_mae:.2f} vs mean-baseline MAE {baseline_mae:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a ridge model to predict moves remaining for the improved bot.", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    train(args.episodes, args.out, args.test_fraction, args.seed)
