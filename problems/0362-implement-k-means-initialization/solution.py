import numpy as np

def kmeans_plus_plus_init(X: np.ndarray, k: int, seed: int = None) -> np.ndarray:
    """
    Initialize k centroids using the K-Means++ algorithm.
    
    Args:
        X: Data points of shape (n_samples, n_features)
        k: Number of centroids to initialize
        seed: Random seed for reproducibility
    
    Returns:
        Centroids of shape (k, n_features)
    """
    if seed is not None:
        np.random.seed(seed)
    first_index = np.random.randint(X.shape[0])
    first_centroid = X[first_index]
    distance_squared = np.zeros(X.shape[0])
    probabilities = np.zeros(X.shape[0])
    for i, item in enumerate(X):
        d_s = np.sum((item - first_centroid)**2)
        distance_squared[i] = d_s

    chosen_indices = [first_index]

    while len(chosen_indices) < k:
        total = distance_squared.sum()
        
        if total > 0:
            probabilities = distance_squared / total
            next_index = np.random.choice(X.shape[0], p=probabilities)
        else:
            remaining = np.setdiff1d(np.arange(X.shape[0]),
            chosen_indices)
            next_index = np.random.choice(remaining)

        chosen_indices.append(next_index)
        new_centroid = X[next_index]
        new_distances = np.sum((X - new_centroid) ** 2, axis = 1)
        distance_squared = np.minimum(distance_squared, new_distances)
    
    return X[chosen_indices]
    





    