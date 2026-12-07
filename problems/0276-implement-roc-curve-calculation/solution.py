import numpy as np

def compute_roc_curve(y_true: list, y_scores: list) -> tuple:
    """
    Compute ROC curve points (FPR, TPR) for binary classification.
    
    Args:
        y_true: Binary ground truth labels (0 or 1)
        y_scores: Predicted scores/probabilities for the positive class
    
    Returns:
        Tuple of (fpr, tpr) where each is a list of floats
    """
    # Your code here
    thresholds = sorted(set(y_scores), reverse=True)

    actual_positives = sum(label == 1 for label in y_true)

    actual_negatives = len(y_true) - actual_positives

    fprs = [0.0]
    tprs = [0.0]

    for threshold in thresholds:
        true_positives = 0
        false_positives = 0



        for label , score in zip(y_true, y_scores):
            if score >= threshold:
                if label == 1:
                    true_positives += 1
                else:
                    false_positives += 1

        fprs.append(false_positives / actual_negatives if actual_negatives else 0.0)
        tprs.append(true_positives / actual_positives if actual_positives else 0.0)

    return fprs, tprs



