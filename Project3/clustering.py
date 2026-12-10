import argparse
from pathlib import Path

import numpy as np

from .analysis_common import Standardizer, episode_paths, load_episode
from .state_features import TABULAR_NAMES


def kmeans(features, cluster_count, seed=440, max_iterations=100):
    features = np.asarray(features, dtype=float)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("features must be a finite two-dimensional array")
    if not 1 <= cluster_count <= len(features):
        raise ValueError("cluster_count must be between 1 and the number of rows")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")

    # Pick different rows as the starting centers.
    rng = np.random.default_rng(seed)
    center_rows = rng.choice(len(features), size=cluster_count, replace=False)
    centers = features[center_rows].copy()
    labels = np.full(len(features), -1, dtype=int)
    distances = np.empty((len(features), cluster_count))

    for _ in range(max_iterations):
        # Assign each row to the nearest center. Squaring preserves the order.
        for cluster in range(cluster_count):
            differences = features - centers[cluster]
            distances[:, cluster] = np.sum(differences ** 2, axis=1)
        new_labels = distances.argmin(axis=1)

        # If no row switched clusters, the centers will stay put.
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels

        # Move each center to the mean of its assigned rows.
        for cluster in range(cluster_count):
            members = features[labels == cluster]
            if len(members):
                centers[cluster] = members.mean(axis=0)
            # An empty cluster keeps its previous center.

    return labels


def _minimum_spanning_tree(distances):
    point_count = len(distances)
    in_tree = np.zeros(point_count, dtype=bool)
    closest_weight = np.full(point_count, np.inf)
    closest_point = np.full(point_count, -1, dtype=int)
    closest_weight[0] = 0
    edges = []

    for _ in range(point_count):
        # Add the outside point with the cheapest link to the tree.
        point = int(np.argmin(closest_weight))
        if closest_point[point] != -1:
            edges.append((closest_weight[point], closest_point[point], point))
        in_tree[point] = True
        closest_weight[point] = np.inf

        # Check whether the new point offers a cheaper link to another point.
        better_link = ~in_tree & (distances[point] < closest_weight)
        closest_weight[better_link] = distances[point, better_link]
        closest_point[better_link] = point

    return sorted(edges)


def _merge_tree(point_count, edges):
    # The first nodes represent individual points. Each merge adds one node.
    parents = list(range(2 * point_count - 1))
    children = []
    sizes = [1] * point_count

    for distance, first_point, second_point in edges:
        # Walk upward to find the current cluster for each end of the edge.
        first_group = first_point
        while parents[first_group] != first_group:
            first_group = parents[first_group]
        second_group = second_point
        while parents[second_group] != second_group:
            second_group = parents[second_group]

        # Edges arrive from shortest to longest, so dense groups merge first.
        merged_group = len(sizes)
        parents[first_group] = merged_group
        parents[second_group] = merged_group
        children.append((first_group, second_group, distance))
        sizes.append(sizes[first_group] + sizes[second_group])

    return children, sizes


def _stable_clusters(children, sizes, point_count, min_cluster_size):
    # Walk the merge tree backward, splitting the group at each cut.
    root = len(sizes) - 1
    start_nodes = [root]
    birth_densities = [0.0]
    stability = [0.0]
    child_clusters = [[]]
    pending = [(root, 0)]

    # Use a tiny distance for exact duplicates so density stays finite.
    smallest_positive = min(
        (distance for _, _, distance in children if distance > 0),
        default=1.0,
    )
    minimum_distance = max(smallest_positive * 1e-12, np.finfo(float).tiny)

    while pending:
        node, cluster = pending.pop()
        left, right, distance = children[node - point_count]
        split_density = 1.0 / max(distance, minimum_distance)
        left_is_large = sizes[left] >= min_cluster_size
        right_is_large = sizes[right] >= min_cluster_size

        if left_is_large and right_is_large:
            # The old cluster ends here and both sides become new clusters.
            stability[cluster] += sizes[node] * (split_density - birth_densities[cluster])
            for child in (left, right):
                child_cluster = len(start_nodes)
                child_clusters[cluster].append(child_cluster)
                start_nodes.append(child)
                birth_densities.append(split_density)
                stability.append(0.0)
                child_clusters.append([])
                pending.append((child, child_cluster))
        elif left_is_large or right_is_large:
            # Drop the small side. The larger side keeps the old cluster ID.
            remaining, dropped = (left, right) if left_is_large else (right, left)
            stability[cluster] += sizes[dropped] * (split_density - birth_densities[cluster])
            pending.append((remaining, cluster))
        else:
            # Neither side can continue as a cluster.
            stability[cluster] += sizes[node] * (split_density - birth_densities[cluster])

    # Compare each cluster with the best combined score below it.
    best_scores = stability.copy()
    keep_cluster = [False] * len(stability)
    for cluster in range(len(stability) - 1, 0, -1):
        child_score = sum(best_scores[child] for child in child_clusters[cluster])
        if stability[cluster] > 0 and stability[cluster] >= child_score:
            keep_cluster[cluster] = True
        else:
            best_scores[cluster] = child_score

    # Leave the root out so the entire dataset is not one cluster by default.
    selected = []
    pending = child_clusters[0].copy()
    while pending:
        cluster = pending.pop()
        if keep_cluster[cluster]:
            selected.append(start_nodes[cluster])
        else:
            pending.extend(child_clusters[cluster])

    return selected


def hdbscan(features, min_cluster_size=10, min_samples=None):
    features = np.asarray(features, dtype=float)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("features must be a finite two-dimensional array")
    if min_cluster_size < 2:
        raise ValueError("min_cluster_size must be at least 2")
    if min_samples is None:
        min_samples = min_cluster_size
    if min_samples < 1:
        raise ValueError("min_samples must be positive")

    point_count = len(features)
    labels = np.full(point_count, -1, dtype=int)
    # min_samples counts other points, so there must be one extra row.
    if point_count < min_cluster_size or point_count <= min_samples:
        return labels

    # Keep one square distance matrix. Work one row at a time to save space.
    distances = np.empty((point_count, point_count))
    for point in range(point_count):
        differences = features - features[point]
        distances[point] = np.sqrt(np.sum(differences ** 2, axis=1))

    # The core distance is the distance to the min_samples-th other point.
    core_distances = np.empty(point_count)
    for point in range(point_count):
        nearest = np.sort(distances[point])
        core_distances[point] = nearest[min_samples]

    # Raise each link's distance if either end is in a sparse neighborhood.
    for point in range(point_count):
        distances[point] = np.maximum(distances[point], core_distances)
        distances[point] = np.maximum(distances[point], core_distances[point])

    edges = _minimum_spanning_tree(distances)
    children, sizes = _merge_tree(point_count, edges)
    selected = _stable_clusters(children, sizes, point_count, min_cluster_size)

    # Give each point under a selected cluster its label. Leave noise at -1.
    for label, node in enumerate(selected):
        pending = [node]
        while pending:
            member = pending.pop()
            if member < point_count:
                labels[member] = label
            else:
                left, right, _ = children[member - point_count]
                pending.extend([left, right])

    return labels


def sample_states(episode_dir, max_episodes, states_per_episode, seed):
    paths = episode_paths(episode_dir)
    rng = np.random.default_rng(seed)

    # Sample across files so a single long trajectory does not fill the input.
    episode_count = min(max_episodes, len(paths))
    episode_indices = rng.choice(len(paths), size=episode_count, replace=False)
    feature_batches = []
    policies = []

    for episode_index in episode_indices:
        episode = load_episode(paths[episode_index], ("tabular_features", "policy", "found"))
        features = episode["tabular_features"]

        # Skip the shared starting state and the final state of successful runs.
        end = len(features) - int(episode["found"])
        if end <= 1:
            continue
        sample_size = min(states_per_episode, end - 1)
        state_indices = rng.choice(np.arange(1, end), size=sample_size, replace=False)
        feature_batches.append(features[state_indices])
        policies.extend([episode["policy"]] * sample_size)

    if not feature_batches:
        raise ValueError("no usable states in the sampled episodes")
    return np.vstack(feature_batches), np.asarray(policies)


def print_clusters(name, labels, features, policies):
    print(f"\n{name}")
    for label in np.unique(labels):
        members = labels == label
        member_count = int(members.sum())
        if label == -1:
            print(f"  Noise: {member_count} states ({member_count / len(labels):.1%})")
            continue

        # Policy names describe the clusters after fitting.
        print(f"  Cluster {label}: {member_count} states")
        for policy in np.unique(policies[members]):
            policy_count = int((members & (policies == policy)).sum())
            print(f"    {policy}: {policy_count} ({policy_count / member_count:.1%})")

        # Show the means in the original units rather than the scaled units.
        means = features[members].mean(axis=0)
        for feature_name, mean in zip(TABULAR_NAMES, means):
            print(f"    {feature_name}: {mean:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cluster saved Project 3 search states.")
    parser.add_argument("--episodes", type=Path, default=Path(__file__).resolve().parent / "episodes")
    parser.add_argument("--max-episodes", type=int, default=100)
    parser.add_argument("--states-per-episode", type=int, default=10)
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--min-cluster-size", type=int, default=10)
    parser.add_argument("--min-samples", type=int)
    parser.add_argument("--seed", type=int, default=440)
    args = parser.parse_args()
    if args.max_episodes < 1 or args.states_per_episode < 1:
        parser.error("episode and state sample sizes must be positive")

    try:
        features, policies = sample_states(
            args.episodes, args.max_episodes, args.states_per_episode, args.seed
        )
        # Scale each column so distances in cells do not drown out probabilities.
        scaler = Standardizer().fit(features)
        scaled_features = scaler.transform(features)
        kmeans_labels = kmeans(scaled_features, args.clusters, seed=args.seed)
        density_labels = hdbscan(scaled_features, args.min_cluster_size, args.min_samples)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    print(f"Clustered {len(features)} sampled states.")
    print_clusters("K-means", kmeans_labels, features, policies)
    print_clusters("HDBSCAN", density_labels, features, policies)
