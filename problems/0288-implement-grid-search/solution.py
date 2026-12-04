import numpy as np
from itertools import product

def grid_search(X_train: np.ndarray, y_train: np.ndarray, 
                X_val: np.ndarray, y_val: np.ndarray,
                param_grid: dict, model_fn: callable, 
                scoring_fn: callable) -> tuple:
    """
    Perform grid search to find optimal hyperparameters.
    
    Args:
        X_train: Training features
        y_train: Training labels  
        X_val: Validation features
        y_val: Validation labels
        param_grid: Dict mapping parameter names to lists of values to try
        model_fn: Function(X_train, y_train, X_val, **params) -> predictions
        scoring_fn: Function(y_true, y_pred) -> score (higher is better)
    
    Returns:
        Tuple of (best_params dict, best_score rounded to 4 decimals)
    """
    names = list(param_grid)

    candidate_lists = [param_grid[name] for name in names]

    best_params = None
    best_score = None
    for values in product(*candidate_lists):
        params = dict(zip(names, values))
        
        predictions = model_fn(X_train, y_train, X_val, **params)
        score = scoring_fn(y_val, predictions)

        if best_score is None or score > best_score:
            best_params = params
            best_score = score

    if best_params is None:
        raise ValueError("无有效参数")
    
    return best_params, round(best_score, 4)




