import numpy as np
import yfinance as yf
from core.types import SpacetimeMetric, QuantumSolitonState
from core.morphisms import (
    evolve_3d_kp_relativistic_matter_wave,
    apply_full_gr_tensor_transformation
)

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

def optimize_pipeline_4(tickers=["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"], period="2y") -> np.ndarray:
    """
    Pipeline 4: High-Alpha (3+1)D Soliton with Dynamic Volatility Metric Warping 
    and Higher-Order Exponent Prediction.
    """
    df = yf.download(tickers, period=period, progress=False)["Close"]
    df = df.dropna(thresh=int(len(df) * 0.9), axis=1).ffill().dropna()
    
    returns = df.pct_change().dropna().to_numpy()
    clean_returns = wavelet_denoise_filter(returns)
    num_periods, num_assets = clean_returns.shape
    
    # Construct N-dimensional asset tensor grid
    grid_size = 16
    field_grid = np.zeros((grid_size, grid_size, grid_size), dtype=np.float64)
    recent_returns = clean_returns[-grid_size:, :num_assets]
    
    for i in range(num_assets):
        asset_stream = recent_returns[:, i]
        x_idx = i % grid_size
        field_grid[x_idx, :, :] += np.outer(asset_stream, np.ones(grid_size))[:grid_size, :grid_size]
        
    # --- DYNAMIC METRIC TENSOR BASED ON MARKET VOLATILITY ---
    # Compute recent portfolio volatility to warp the spacetime background metric
    recent_vol = np.mean(np.std(recent_returns, axis=0))
    time_curvature = -1.0 - min(max(recent_vol * 2.0, 0.1), 0.5) # Warps metric based on real-world volatility
    
    metric_tensor = np.diag([time_curvature, 1.0, 1.0, 1.0])
    spacetime_metric = SpacetimeMetric(tensor=metric_tensor)
    
    soliton_state = QuantumSolitonState(
        field=field_grid,
        metric=spacetime_metric,
        coords=np.array([2.0, 0.0, 0.0, 0.0]),
        hbar_eff=1.0
    )
    
    # --- HIGH-DISPERSION PROFIT ENGINE ---
    # Higher dispersion coefficient amplifies non-linear wave shaping for aggressive alpha capture
    evolution_operator = evolve_3d_kp_relativistic_matter_wave(dt=0.08, dispersion_coeff=0.15)
    evolved_state = evolution_operator(soliton_state)
    
    # Relativistic Lorentz boost tensor
    boost_tensor = np.array([
        [1.05, 0.1,  0.0,  0.0],
        [0.1,  1.05, 0.0,  0.0],
        [0.0,  0.0,  1.0,  0.0],
        [0.0,  0.0,  0.0,  1.0]
    ])
    transform_functor = apply_full_gr_tensor_transformation(boost_tensor)
    transformed_state = transform_functor(evolved_state)
    
    # --- HIGHER-ORDER EXPONENT PREDICTION EXTRACTION ---
    # Hunt for the highest-order rates of change and exponential growth exponents in the wave packet
    asset_growth_scores = np.zeros(num_assets)
    for i in range(num_assets):
        x_idx = i % grid_size
        node_field = transformed_state.field[x_idx, :, :]
        
        # Calculate first and second-order gradients (acceleration and jerk of the wave packet)
        grad_1 = np.gradient(node_field, axis=0)
        grad_2 = np.gradient(grad_1, axis=0)
        
        # Isolate the maximum exponential growth exponent node
        peak_amplitude = np.max(node_field)
        acceleration_factor = np.mean(np.abs(grad_2)) + 1e-4
        
        # Higher-order exponent scoring function targeting high-velocity momentum winners
        asset_growth_scores[i] = max(peak_amplitude * np.exp(acceleration_factor * 0.1), 0.001)
        
    total_score = np.sum(asset_growth_scores)
    if total_score == 0 or np.isnan(total_score):
        weights = np.ones(num_assets) / num_assets
    else:
        weights = asset_growth_scores / total_score
        
    return weights[:num_assets]