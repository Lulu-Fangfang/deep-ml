import numpy as np


def hard_voting_classifier(predictions: list[list[int]]) -> list[int]:
    """
    Implement a hard voting classifier using majority vote.
    
    Args:
        predictions: 2D list where predictions[i][j] is classifier i's prediction for sample j
        
    Returns:
        List of final predictions using majority vote
    """
    predictions = np.asarray(predictions, dtype = int)

    result = []
    for i in range(predictions.shape[1]):
        idx_row_v , counts= np.unique(predictions[:, i], return_counts=True,axis = 0)
        max_idx = np.argmax(counts)
        result.append(idx_row_v[max_idx])

    return result
