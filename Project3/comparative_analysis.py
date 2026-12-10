from pathlib import Path
import numpy as np

def kmeans(X, k, seed=440, max_iter=100):
    rng = np.random.default_rng(seed)
    # Start with randomly chosen rows as the initial centers.
    features = X
    centers = features[rng.choice(len(features), size=k, replace=False)].copy()

    for _ in range(max_iter):
        # distances[i, j] is the squared distance from one state to one center.
        distances = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        # Assign each state to its closest center before updating the centers.
        labels = distances.argmin(axis=1)

        # Keep the old center if no states were assigned to it.
        new_centers = centers.copy()
        for j in range(k):
            members = features[labels == j]
            if len(members):
                new_centers[j] = members.mean(axis=0)

        if np.allclose(centers, new_centers):
            break
        centers = new_centers

    return labels



# TODO: Sample states across episodes before scaling features and running K-means or DBSCAN.
# Summarize each cluster by its feature values and mix of policies.


if __name__ == "__main__":
    episode_dir = Path("Project3/episodes-8000")
    path = episode_dir / "D50_seed471_0000_BaselineTypeBBot.npz"

    with np.load(path, allow_pickle=False) as episode:
        print(episode.files)
        print("Policy", episode["policy"].item())
        print("Total moves", episode["move_counts"][-1])
        print("Feature names", episode["feature_names"].tolist())

        # Each row describes the same snapshot across these arrays.
        print("Tabular features at snapshot 0", episode["tabular_features"][0])
        print("Moves left at snapshot 0", episode["moves_remaining"][0])
        print("Moves between the first few snapshots", np.diff(episode["move_counts"])[:5])
