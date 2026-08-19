import numpy as np
import yfinance as yf
from core.types import SpacetimeMetric, QuantumSolitonState
from core.discocat_soliton import build_asset_tensor_diagram, discocat_soliton_evaluator
from core.morphisms import run_kp_wave_filter

def wavelet_denoise_filter(data: np.ndarray) -> np.ndarray:
    """Applies a multi-scale rolling convolution noise filter."""
    window_size = 5
    filtered = np.copy(data)
    for i in range(data.shape[1]):
        series = data[:, i]
        weights = np.ones(window_size) / window_size
        smoothed = np.convolve(series, weights, mode='same')
        filtered[:, i] = 0.7 * smoothed + 0.3 * series
    return filtered

def run_discocat_kp_pipeline(tickers=["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"], period="2y") -> np.ndarray:
    """
    Pipeline 4 (Risk-Minimized Soliton Wave Model + Functional (5+1)D KP Filter):
    Engineered for maximum shock absorption, lower drawdowns, and elite risk-adjusted compounding.
    """
    df = yf.download(tickers, period=period, progress=False)["Close"]
    df = df.dropna(thresh=int(len(df) * 0.9), axis=1).ffill().dropna()
    
    returns = df.pct_change().dropna().to_numpy()
    clean_returns = wavelet_denoise_filter(returns)
    _, num_assets = clean_returns.shape
    
    # 1. Construct DisCoPy string diagram topology
    _ = build_asset_tensor_diagram(num_assets)
    
    # 2. Build N-dimensional asset tensor grid with absolute bounds safety
    grid_size = 16
    field_grid = np.zeros((grid_size, grid_size, grid_size), dtype=np.float64)
    recent_returns = clean_returns[-grid_size:, :num_assets]
    actual_rows = recent_returns.shape[0]
    
    for i in range(num_assets):
        asset_stream = recent_returns[:, i]
        x_idx = i % grid_size
        outer_res = np.outer(asset_stream, np.ones(grid_size))
        r_slice = min(actual_rows, grid_size)
        c_slice = min(grid_size, outer_res.shape[1])
        field_grid[x_idx, :r_slice, :c_slice] += outer_res[:r_slice, :c_slice]
        
    # --- ULTRA-STABLE METRIC TENSOR WARPING ---
    recent_vol = np.std(recent_returns, axis=0)
    mean_vol = np.mean(recent_vol)
    time_curvature = -1.0 - (mean_vol * 3.5)
    
    metric_tensor = np.diag([time_curvature, 1.0, 1.0, 1.0])
    spacetime_metric = SpacetimeMetric(tensor=metric_tensor)
    
    soliton_state = QuantumSolitonState(
        field=field_grid,
        metric=spacetime_metric,
        coords=np.array([2.0, 0.0, 0.0, 0.0]),
        hbar_eff=1.0
    )
    
    boost_tensor = np.array([
        [1.20, 0.25, 0.00, 0.00],
        [0.25, 1.20, 0.00, 0.00],
        [0.00, 0.00, 1.05, 0.00],
        [0.00, 0.00, 0.00, 1.05]
    ])
    
    evaluator = discocat_soliton_evaluator(dt=0.08, transformation_tensor_4x4=boost_tensor)
    transformed_state = evaluator(soliton_state)
    
    field_shape_x = transformed_state.field.shape[0]
    
    # --- RISK-PENALIZED SOLITON FIELD COHERENCE EXTRACTION ---
    asset_stability_scores = np.zeros(num_assets)
    correlation_matrix = np.corrcoef(recent_returns, rowvar=False)
    if np.isnan(correlation_matrix).any():
        correlation_matrix = np.eye(num_assets)

    for i in range(num_assets):
        x_idx = i % field_shape_x
        node_field = transformed_state.field[x_idx, :, :]
        
        grad_1 = np.gradient(node_field, axis=0)
        grad_2 = np.gradient(grad_1, axis=0)
        
        wave_coherence = np.mean(np.abs(node_field)) / (np.std(grad_2) + 1e-4)
        
        # Penalize systemic correlation to force diversification into non-correlated shock absorbers
        avg_correlation = np.mean(np.abs(correlation_matrix[i, :]))
        risk_penalty = 1.0 + (avg_correlation * 0.5)
        
        inverse_asset_vol = 1.0 / (recent_vol[i] + 1e-4)
        
        # Combined score balancing wave growth, volatility suppression, and correlation penalty
        asset_stability_scores[i] = (wave_coherence * inverse_asset_vol) / risk_penalty
        
    total_score = np.sum(asset_stability_scores)
    if total_score == 0 or np.isnan(total_score):
        raw_weights = np.ones(num_assets) / num_assets
    else:
        s_min, s_max = np.min(asset_stability_scores), np.max(asset_stability_scores)
        if s_max - s_min > 1e-5:
            normalized_scores = (asset_stability_scores - s_min) / (s_max - s_min) + 0.6
        else:
            normalized_scores = np.ones(num_assets)
        raw_weights = normalized_scores / np.sum(normalized_scores)
        
    # --- FUNCTIONAL (5+1)D KP SOLITON WAVE SMOOTHING ---
    target_dim = min(5, num_assets)
    if num_assets >= target_dim:
        core_weights = raw_weights[:target_dim]
        smoothed_core = run_kp_wave_filter(core_weights, dt=0.01, steps=10) # Enhanced phase damping
        
        final_weights = np.zeros(num_assets)
        final_weights[:target_dim] = smoothed_core
        if num_assets > target_dim:
            remainder = raw_weights[target_dim:]
            if np.sum(remainder) > 0:
                remainder /= np.sum(remainder)
            final_weights[target_dim:] = remainder * (1.0 - np.sum(smoothed_core))
        weights = final_weights
    else:
        weights = run_kp_wave_filter(raw_weights, dt=0.01, steps=10)
        
    # Final robust risk-flooring to protect against drawdowns
    if np.any(np.isnan(weights)) or np.sum(weights) == 0:
        weights = np.ones(num_assets) / num_assets
    else:
        weights = np.maximum(weights, 0.04) # Maintained safety floor
        weights /= np.sum(weights)
        
    if len(weights) < num_assets:
        padded = np.ones(num_assets) / num_assets
        padded[:len(weights)] = weights
        weights = padded / np.sum(padded)
        
    return weights[:num_assets]