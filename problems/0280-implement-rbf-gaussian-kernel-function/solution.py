import numpy as np

def rbf_kernel(X1: np.ndarray, X2: np.ndarray, gamma: float) -> np.ndarray:
    """
    Compute the RBF (Gaussian) kernel matrix between X1 and X2.
    
    Args:
        X1: First set of samples with shape (n1, d)
        X2: Second set of samples with shape (n2, d)
        gamma: Kernel coefficient (controls kernel width)
    
    Returns:
        Kernel matrix of shape (n1, n2)
    """
    # Your code here
    X1 = np.asarray(X1, dtype = float)
    X2 = np.asarray(X2, dtype = float)
    row_1 = len(X1)
    row_2 = len(X2)

    k = np.zeros((row_1, row_2),dtype = float)

    for i in range(row_1):
        for j in range(row_2):
            diff = X1[i] - X2[j]
            distance = (np.linalg.norm(diff, ord = 2))**2
            k[i,j] = np.exp(-gamma * distance)
    
    return k


