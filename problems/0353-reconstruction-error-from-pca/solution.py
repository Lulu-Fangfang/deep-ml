import numpy as np

def pca_reconstruction_error(X: np.ndarray, n_components: int) -> float:
    """
    Compute the mean squared reconstruction error from PCA.
    
    Args:
        X: Data matrix of shape (n_samples, n_features)
        n_components: Number of principal components to keep
        
    Returns:
        The mean squared reconstruction error (float)
    """

    
    X = np.asarray(X, dtype = float)
    n_samples = X.shape[0]
    X_f_mean = np.mean(X, axis = 0)
    X_center = X - X_f_mean

    C = (X_center.T @ X_center) / (n_samples - 1)
    t_vec, t_v = np.linalg.eigh(C)
    W = np.empty((X_center.shape[1], 0))
    for i in range(n_components):
        W = np.append(W, t_v[:,-(i + 1)].reshape(-1,1) ,axis = 1)
    
    Z = X_center @ W
    
    X_reconstructed = Z @ W.T + X_f_mean

    mse = np.mean((X - X_reconstructed) ** 2)
    
    return mse



