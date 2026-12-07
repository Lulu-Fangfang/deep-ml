import numpy as np

def roc_curve(y_true, y_scores):
    thresholds = sorted(set(y_scores), reverse=True)

    positives = sum(y_true)
    negatives = len(y_true) - positives

    fprs = [0.0]
    tprs = [0.0]

    for threshold in thresholds:
        tp = 0
        fp = 0

        for label, score in zip(y_true, y_scores):
            if score >= threshold:
                if label == 1:
                    tp += 1
                else:
                    fp += 1

        fprs.append(fp / negatives if negatives else 0.0)
        tprs.append(tp / positives if positives else 0.0)

    return fprs, tprs


def calculate_auc(y_true, y_scores):
    """
    Calculate the Area Under the ROC Curve (AUC).
    
    Args:
        y_true: List or array of binary ground truth labels (0 or 1)
        y_scores: List or array of predicted probabilities or confidence scores
        
    Returns:
        AUC value as a float
    """
    # Your code here

    if 0 not in y_true or 1 not in y_true:
        return 0.0

    fprs, tprs = roc_curve(y_true, y_scores)

    auc = 0.0
    for i in range(1, len(fprs)):
        width = fprs[i] - fprs[i - 1]
        average_height = (tprs[i] + tprs[i - 1]) / 2

        auc += width * average_height
    return auc


