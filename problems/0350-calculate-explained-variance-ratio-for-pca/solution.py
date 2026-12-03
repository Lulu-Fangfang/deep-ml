import numpy as np

def explained_variance_ratio(X):
    """
    Calculate the explained variance ratio for PCA.
    
    Args:
        X: Data matrix of shape (n_samples, n_features)
    
    Returns:
        List of explained variance ratios sorted in descending order
    """
    # Your code here
    X = np.asarray(X , dtype = float)
    X_centered = X - np.mean(X, axis = 0)

    singular_values = np.linalg.svd(X_centered, compute_uv = False)

    variance_weights = singular_values ** 2
    total = variance_weights.sum()

    if total == 0:
        return np.zeros_like(variance_weights).tolist()

    return (variance_weights / total).tolist()