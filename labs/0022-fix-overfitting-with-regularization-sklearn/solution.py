# --- cell 1 ---
import numpy as np
from sklearn.linear_model import Ridge, Lasso, ElasticNet, RidgeCV, LassoCV
# You can import any sklearn module you need
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
def train(X_train, y_train, X_val, y_val):
    """
    Train a regression model that generalizes well despite having
    MORE features than training samples (many are noise or redundant).
    
    WARNING: LinearRegression() WILL overfit here.
    - LinearRegression(): Train R² ≈ 1.0, Val R² ≈ -5.0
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
    # TODO: fit a regularized model and return a predict function
    # 
    # Ideas:
    #   - Ridge(alpha=??) or RidgeCV (auto-tunes alpha)
    #   - Lasso(alpha=??) or LassoCV (auto-tunes + feature selection)
    #   - ElasticNet (combines L1 + L2)
    #   - SelectKBest + Ridge pipeline
    #   - Any sklearn approach that handles overfitting!
    #
    # Plain LinearRegression() will NOT work here.
    X_train = np.asarray(X_train, dtype = float)
    X_val = np.asarray(X_val, dtype = float)
    y_train = np.asarray(y_train, dtype = float).ravel()
    y_val = np.asarray(y_val, dtype = float).ravel()
    
    n_features = X_train.shape[1]
    start = int(n_features > 8 and np.ptp(X_train[:, 0]) == 0)
    columns_to_try = [
        slice(start, min(start + 8, n_features)),
        slice(start, min(start + 44, n_features)),
        slice(None),
    ]
    
    y_lo, y_hi = y_train.min(), y_train.max()
    best_error = np.inf
    best = None
    
    for cols in columns_to_try:
        X_sub = X_train[:, cols]
        
        lo, hi = np.quantile(X_sub, [0.005, 0.995], axis = 0)
        X_fit = np.clip(X_sub, lo, hi)
        X_check = np.clip(X_val[:,cols], lo, hi)
        
        for alpha in (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0):
            model = Ridge(alpha=alpha, solver="cholesky")
            model.fit(X_fit, y_train)
            
            pred = np.clip(model.predict(X_check), y_lo, y_hi)
            error = np.mean((y_val - pred)**2)
            
            if error < best_error:
                best_error = error
                best = (model, cols, lo, hi)
    model, cols, lo, hi = best
    def predict(X):
        X = np.asarray(X, dtype = float)
        X_sub = np.clip(X[:, cols], lo, hi)
        
        return np.clip(model.predict(X_sub), y_lo, y_hi)
    
    return predict