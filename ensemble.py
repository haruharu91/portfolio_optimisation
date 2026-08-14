import numpy as np

def compute_ensemble_weights(weights_list: list) -> np.ndarray:
    """Blends multiple strategy weight vectors into a single robust ensemble allocation."""
    stacked = np.array(weights_list)
    averaged = np.mean(stacked, axis=0)
    # Normalize to ensure weights sum to 1.0
    if np.sum(averaged) > 0:
        return averaged / np.sum(averaged)
    return np.ones(weights_list[0].shape) / len(weights_list[0])