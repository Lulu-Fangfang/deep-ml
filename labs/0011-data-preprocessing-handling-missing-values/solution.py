# --- cell 1 ---
import numpy as np

def impute(X: np.ndarray) -> np.ndarray:
    '''
    Fill in missing values (NaN) in the input array.
    
    Args:
        X: Array with possible NaN values, shape (n_samples, n_features)
    
    Returns:
        X_clean: Array with no NaN values, same shape as X
    '''
    X_clean = X.copy()
    
    for j in range(X_clean.shape[1]):
        missing = np.isnan(X_clean[:, j])
        if missing.any():
            observed = X_clean[~missing, j]
            X_clean[missing, j] = np.median(observed) if observed.size else 0.0
    return X_clean