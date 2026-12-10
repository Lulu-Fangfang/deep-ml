# --- cell 1 ---
import numpy as np

def train(X_train, y_train, X_val, y_val):
    """
    Train a regression model that generalizes well despite having
    MORE features than training samples (many are noise or redundant).
    
    WARNING: An unregularized approach WILL overfit here.
    - Unregularized OLS: Train R² ≈ 1.0, Val R² ≈ -5.0
    - You need regularization to pass!
    
    Args:
        X_train: numpy array of shape (n_samples, n_features) -- standardized
                 (~250 samples, ~264 features -- more features than samples!)
        y_train: numpy array of shape (n_samples,) -- target values
        X_val:   numpy array of shape (n_val, n_features) -- standardized
        y_val:   numpy array of shape (n_val,) -- validation targets
    
    Returns:
        predict: callable that takes X (n, n_features) and returns y_pred (n,)
    """
    # TODO: implement a training strategy that avoids overfitting
    # Some ideas:
    #   - Ridge regression (L2): add alpha * ||W||^2 to loss
    #   - Gradient descent with L2 penalty
    #   - Feature selection (remove low-variance or uncorrelated features)
    #   - Early stopping on gradient descent
    #   - Any combination of the above!
    
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64).reshape(-1)
    
    def transform(A, mean, scale, center):
        A = (np.asarray(A, dtype=np.float64) - mean) / scale
        return np.clip(A, -5.0, 5.0) - center
        
    def prepare(A):
        mean = A.mean(axis=0)
        scale = A.std(axis=0)
        scale = np.where(scale > 1e-10, scale, 1.0)
        Z = transform(A, mean, scale, 0.0)
        center = Z.mean(axis=0)
        
        return Z - center, (mean, scale, center)
        
    alphas = np.asarray([1.0, 5.0, 20.0, 80.0, 320.0, 1280.0])
    errors = np.zeros(alphas.size)
    
    folds = np.array_split(np.random.default_rng(42).permutation(len(y)), 5)
    
    for i , val in enumerate(folds):
        fit = np.concatenate([fold for j , fold in enumerate(folds) if j != i])
        Z, params = prepare(X[fit])
        y_mean = y[fit].mean()
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        projected = U.T @ (y[fit] - y_mean)
        weights = Vt.T @ (
            (s * projected)[:, None] / (s[:, None] ** 2 + alphas)
        )    
        preds = transform(X[val], *params) @ weights + y_mean
        errors += np.sum((preds - y[val, None]) ** 2, axis=0)
        
    alpha = alphas[np.argmin(errors)]
    
    Z, params = prepare(X)
    y_mean = y.mean()
    
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    weights = Vt.T @ ((s / (s * s + alpha)) * (U.T @ (y - y_mean)))
    y_min, y_max = y.min(), y.max()
    
    def predict(X_new):
        X_new = np.atleast_2d(np.asarray(X_new, dtype = np.float64))
        preds = transform(X_new, * params) @ weights + y_mean
        
        return np.clip(preds, y_min, y_max)
        
    return predict