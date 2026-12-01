from typing import Tuple
import numpy as np

def early_stopping(val_losses: list[float], patience: int, min_delta: float) -> Tuple[int, int]:
    # Your code here
    best_epoch = 0
    best_loss = val_losses[0]
    no_improvement = 0

    for epoch, loss in enumerate(val_losses[1:], start = 1):
        if best_loss - loss > min_delta:
            best_loss = loss
            best_epoch = epoch
            no_improvement = 0
        else:
            no_improvement += 1
            if no_improvement >= patience:
                return epoch, best_epoch
    return  len(val_losses) - 1, best_epoch


