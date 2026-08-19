import numpy as np

def compute_ensemble_weights(weights_list: list, metrics_list: list = None) -> tuple:
    """
    Blends multiple strategy weight vectors into a single robust ensemble allocation
    and returns both the final weights and the underlying performance scalars.
    """
    stacked = np.array(weights_list)
    
    # If no metrics are provided, fall back to standard equal-weight averaging
    if metrics_list is None or len(metrics_list) != len(weights_list):
        scalars = np.ones(len(weights_list)) / len(weights_list)
    else:
        scores = np.zeros(len(weights_list))
        for i, m in enumerate(metrics_list):
            sharpe = max(m.get('Sharpe Ratio', 1.0), 0.01)
            total_return = max(m.get('Total Return', 0.01), 0.001)
            
            # Use Sharpe multiplied by Total Return to reward actual capital growth 
            # while preventing low-volatility stagnation from artificially inflating scores.
            scores[i] = sharpe * total_return
            
        total_score = np.sum(scores)
        if total_score > 0 and not np.isnan(total_score):
            scalars = scores / total_score
        else:
            scalars = np.ones(len(weights_list)) / len(weights_list)
            
    # Compute weighted sum across pipelines
    averaged = np.sum(stacked * scalars[:, np.newaxis], axis=0)

    # Normalize to ensure weights sum to 1.0
    averaged = np.maximum(averaged, 0.0)
    if np.sum(averaged) > 0:
        final_weights = averaged / np.sum(averaged)
    else:
        final_weights = np.ones(weights_list[0].shape) / len(weights_list[0])
        
    return final_weights, scalars