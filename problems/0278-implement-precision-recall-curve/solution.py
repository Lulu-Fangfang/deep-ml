import numpy as np

def precision_recall_curve(y_true: list, y_scores: list) -> tuple:
    """
    Compute precision-recall pairs for different probability thresholds.
    
    Args:
        y_true: List of true binary labels (0 or 1)
        y_scores: List of predicted probabilities or confidence scores
    
    Returns:
        Tuple of (precisions, recalls, thresholds) where each is a list
    """
    # Your code here
    thresholds = sorted(set(y_scores), reverse=True)
    actual_positives = sum(label == 1 for label in y_true)
    precisions, recalls = [], []
    
    for threshold in thresholds:
        predicted_positives = 0
        true_positives = 0

        for label , score in zip(y_true, y_scores):
            if score >= threshold:
                predicted_positives += 1
                if label == 1:
                    true_positives += 1

        precision = true_positives / predicted_positives if predicted_positives else 1.0
        recall = true_positives / actual_positives if actual_positives else 0.0

        precisions.append(precision)
        recalls.append(recall)

    return precisions, recalls, thresholds


