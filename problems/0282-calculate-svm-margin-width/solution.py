import numpy as np

def svm_margin_width(w: np.ndarray) -> float:
    """
    Calculate the margin width of a linear SVM classifier.
    
    Parameters:
    w : np.ndarray - weight vector defining the hyperplane
    
    Returns:
    float - the total margin width
    """
    w_l2 = np.linalg.norm(w, ord=2)
    if w_l2 == 0:
        return 0.0
    return round(2 / w_l2, 4)