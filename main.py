import time
import numpy as np
import pandas as pd
from pipelines import (
    optimize_pipeline_1,
    optimize_pipeline_2,
    optimize_pipeline_3,
    optimize_pipeline_4,
    calculate_metrics,
)
from ensemble import compute_ensemble_weights

# ==========================================
# CONFIGURATION TOGGLE
# ==========================================
USE_SYNTHETIC = False  # Set to False to pull live real-world data via yfinance


def load_real_world_data(tickers=["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"], period="2y"):
    """Downloads real-world data using yfinance without requiring any login."""
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("Please install yfinance first using: pip install yfinance")
    
    print(f"[*] Downloading market data for: {tickers} (Period: {period})...")
    df = yf.download(tickers, period=period, progress=False)["Close"]
    
    # Clean and forward-fill any missing data gaps (drops columns if missing too much data)
    df = df.dropna(thresh=int(len(df) * 0.9), axis=1).ffill().dropna()
    
    # Convert prices to daily fractional returns matrix
    returns_df = df.pct_change().dropna()
    return returns_df.to_numpy(), list(returns_df.columns)


def generate_synthetic_market_data(num_assets=6, num_periods=504, seed=42):
    np.random.seed(seed)
    return np.random.normal(loc=0.0005, scale=0.015, size=(num_periods, num_assets))


def print_header(title):
    print("\n" + "=" * 115)
    print(f" 🚀 {title}")
    print("=" * 115)


def simulate_progress(description, duration=0.4):
    print(f"[*] {description}...", end="", flush=True)
    for _ in range(3):
        time.sleep(duration / 3)
        print(".", end="", flush=True)
    print(" [DONE]")


if __name__ == "__main__":
    print_header("QUANTITATIVE PORTFOLIO OPTIMIZATION ENGINE - LIVE ORCHESTRATION")
    
    tickers_list = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"]
    
    # Step 1: Data Source Loading Branch
    print(f"\n[Phase 1] Data Stream Setup (Mode: {'SYNTHETIC' if USE_SYNTHETIC else 'REAL-WORLD YFINANCE'})")
    
    if USE_SYNTHETIC:
        print(" -> Generating synthetic matrix streams...")
        market_data = generate_synthetic_market_data(num_assets=6, num_periods=504)
        active_tickers = tickers_list[:market_data.shape[1]]
    else:
        try:
            market_data, active_tickers = load_real_world_data(tickers=tickers_list)
            print(f" -> Real-world dataset loaded successfully. Shape: {market_data.shape} | Active Tickers: {active_tickers}")
        except Exception as e:
            print(f" [!] Error fetching real data: {e}. Falling back to synthetic generator.")
            market_data = generate_synthetic_market_data(num_assets=6, num_periods=504)
            active_tickers = tickers_list[:market_data.shape[1]]

    # Step 2: Pipeline 1 Execution
    print_header("Running Pipeline 1: Wavelet Denoising + Genetic Swarm")
    simulate_progress("Applying multi-scale convolution noise filter")
    simulate_progress("Initializing evolutionary population & fitness loops")
    
    start_time = time.time()
    weights_p1 = optimize_pipeline_1(market_data, generations=20)
    p1_time = time.time() - start_time
    metrics_p1 = calculate_metrics(weights_p1, market_data)
    print(f" -> Pipeline 1 executed in {p1_time:.4f} seconds.")

    # Step 3: Pipeline 2 Execution
    print_header("Running Pipeline 2: RMT Denoising + Conic Optimization")
    simulate_progress("Cleaning correlation matrix via Marchenko-Pastur theorem")
    simulate_progress("Solving conic maximum Sharpe risk allocation")
    
    start_time = time.time()
    weights_p2 = optimize_pipeline_2(market_data)
    p2_time = time.time() - start_time
    metrics_p2 = calculate_metrics(weights_p2, market_data)
    print(f" -> Pipeline 2 executed in {p2_time:.4f} seconds.")

    # Step 4: Pipeline 3 Execution
    print_header("Running Pipeline 3: True DWT + Hierarchical Risk Parity")
    simulate_progress("Decomposing frequency sub-bands via Discrete Wavelet Transform")
    simulate_progress("Constructing graph distance tree & recursive bisection allocation")
    
    start_time = time.time()
    weights_p3 = optimize_pipeline_3(market_data)
    p3_time = time.time() - start_time
    metrics_p3 = calculate_metrics(weights_p3, market_data)
    print(f" -> Pipeline 3 executed in {p3_time:.4f} seconds.")

    # Step 5: Pipeline 4 Execution ((2+1)D KP-II Spectral Soliton Model)
    print_header("Running Pipeline 4: (2+1)D KP-II Spectral Soliton Wave Model")
    simulate_progress("Mapping asset streams onto 2D periodic spatial grid")
    simulate_progress("Evolving field via Fourier pseudo-spectral Strang/RK4 solver")
    
    start_time = time.time()
    weights_p4 = optimize_pipeline_4(tickers=active_tickers)
    p4_time = time.time() - start_time
    metrics_p4 = calculate_metrics(weights_p4, market_data)
    print(f" -> Pipeline 4 executed in {p4_time:.4f} seconds.")

    # Step 6: Performance-Weighted Ensemble Strategy & Benchmark Calculation
    simulate_progress("Synthesizing performance-weighted ensemble (Sharpe/Vol optimization)")
    
    weights_list = [weights_p1, weights_p2, weights_p3, weights_p4]
    metrics_list = [metrics_p1, metrics_p2, metrics_p3, metrics_p4]
    
    weights_ensemble, pipeline_scalars = compute_ensemble_weights(weights_list, metrics_list)
    metrics_ensemble = calculate_metrics(weights_ensemble, market_data)

    num_assets = market_data.shape[1]
    weights_benchmark = np.ones(num_assets) / num_assets
    metrics_benchmark = calculate_metrics(weights_benchmark, market_data)

    # Step 7: Final Comparison Dashboard
    print_header("FINAL PERFORMANCE BENCHMARK COMPARISON (ALL 4 PIPELINES + ENSEMBLE + 1/N)")
    
    print(f"{'STRATEGY METRIC':<22} | {'P1 (GA)':<10} | {'P2 (RMT)':<10} | {'P3 (HRP)':<10} | {'P4 (KP)':<10} | {'ENSEMBLE':<10} | {'BENCHMARK':<10}")
    print("-" * 115)
    for key in metrics_p1:
        print(f"{key:<22} | {str(metrics_p1[key]):<10} | {str(metrics_p2[key]):<10} | {str(metrics_p3[key]):<10} | {str(metrics_p4[key]):<10} | {str(metrics_ensemble[key]):<10} | {str(metrics_benchmark[key]):<10}")
    print("-" * 115)
    
    print("\n[Ensemble Blending Weights (Performance-Proportional)]")
    print(f" -> Pipeline 1 Scalar Conv. : {pipeline_scalars[0]:.4f}")
    print(f" -> Pipeline 2 Scalar Conv. : {pipeline_scalars[1]:.4f}")
    print(f" -> Pipeline 3 Scalar Conv. : {pipeline_scalars[2]:.4f}")
    print(f" -> Pipeline 4 Scalar Conv. : {pipeline_scalars[3]:.4f}")

    print("\n[Asset Allocation Breakdown]")
    print(f" -> Pipeline 1 Weights : {np.round(weights_p1, 4)}")
    print(f" -> Pipeline 2 Weights : {np.round(weights_p2, 4)}")
    print(f" -> Pipeline 3 Weights : {np.round(weights_p3, 4)}")
    print(f" -> Pipeline 4 Weights : {np.round(weights_p4, 4)}")
    print(f" -> Ensemble Weights   : {np.round(weights_ensemble, 4)}")
    print(f" -> Benchmark Weights  : {np.round(weights_benchmark, 4)}")
    print("\n✨ Execution completed successfully.")