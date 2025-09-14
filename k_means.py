import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs


def chebyshev_distance(a, b):
    return np.max(np.abs(a - b), axis=1)


class KMeansChebyshev:
    def __init__(self, k=3, max_iters=100, random_state=None):
        self.k = k
        self.max_iters = max_iters
        self.random_state = random_state

    def fit(self, X):
        np.random.seed(self.random_state)
        n_samples, _ = X.shape
        

        random_indices = np.random.choice(n_samples, self.k, replace=False)
        self.centroids = X[random_indices]

        for _ in range(self.max_iters):
            distances = np.array([chebyshev_distance(X, centroid) for centroid in self.centroids])
            self.labels = np.argmin(distances, axis=0)


            new_centroids = np.array([X[self.labels == i].mean(axis=0) if len(X[self.labels == i]) > 0 else self.centroids[i] for i in range(self.k)])
            if np.allclose(self.centroids, new_centroids):
                break
            self.centroids = new_centroids

    def predict(self, X):
        distances = np.array([chebyshev_distance(X, centroid) for centroid in self.centroids])
        return np.argmin(distances, axis=0)


def plot_clusters(X, labels, centroids, file_path=None):
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', marker='o', alpha=0.7)
    plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='x', s=200, linewidths=2)
    plt.title("K-Means Clustering (Chebyshev Distance)")
    plt.grid(True)
    if file_path:
        plt.savefig(file_path)
    else:
        plt.show()


if __name__ == '__main__':
    X, y_true = make_blobs(n_samples=300, centers=3, cluster_std=1.0, random_state=42)

    model = KMeansChebyshev(k=3, random_state=42)
    model.fit(X)
    labels = model.predict(X)

    plot_clusters(X, labels, model.centroids, file_path="kmeans_chebyshev_result.png")
