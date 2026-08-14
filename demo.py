import time
import numpy as np
import pandas as pd
from main import (
    generate_synthetic_market_data,
    optimize_pipeline_1,
    optimize_pipeline_2,
    optimize_pipeline_3,
    calculate_metrics,
)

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
    # Download adjusted close prices
    df = yf.download(tickers, period=period, progress=False)["Close"]
    
    # Clean and forward-fill any missing data gaps
    df = df.dropna(thresh=int(len(df) * 0.9), axis=1).ffill().dropna()
    
    # Convert prices to daily fractional returns matrix
    returns_df = df.pct_change().dropna()
    return returns_df.to_numpy()


def print_header(title):
    print("\n" + "=" * 80)
    print(f" 🚀 {title}")
    print("=" * 80)


def simulate_progress(description, duration=0.6):
    print(f"[*] {description}...", end="", flush=True)
    for _ in range(3):
        time.sleep(duration / 3)
        print(".", end="", flush=True)
    print(" [DONE]")


if __name__ == "__main__":
    print_header("QUANTITATIVE PORTFOLIO OPTIMIZATION ENGINE - LIVE DEMO")
    
    # Step 1: Data Source Loading Branch
    print(f"\n[Phase 1] Data Stream Setup (Mode: {'SYNTHETIC' if USE_SYNTHETIC else 'REAL-WORLD YFINANCE'})")
    
    if USE_SYNTHETIC:
        print(" -> Generating synthetic matrix streams...")
        market_data = generate_synthetic_market_data(num_assets=6, num_periods=504)
    else:
        try:
            market_data = load_real_world_data()
            print(f" -> Real-world dataset loaded successfully. Shape: {market_data.shape}")
        except Exception as e:
            print(f" [!] Error fetching real data: {e}. Falling back to synthetic generator.")
            market_data = generate_synthetic_market_data(num_assets=6, num_periods=504)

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

    # Step 5: Calculate Equal-Weight (1/N) Benchmark
    num_assets = market_data.shape[1]
    weights_benchmark = np.ones(num_assets) / num_assets
    metrics_benchmark = calculate_metrics(weights_benchmark, market_data)

    # Step 6: Final Comparison Dashboard
    print_header("FINAL PERFORMANCE BENCHMARK COMPARISON (ALL 3 PIPELINES + 1/N)")
    
    print(f"{'STRATEGY METRIC':<22} | {'P1 (Wavelet+GA)':<16} | {'P2 (RMT+Conic)':<16} | {'P3 (DWT+HRP)':<16} | {'BENCHMARK':<10}")
    print("-" * 96)
    for key in metrics_p1:
        print(f"{key:<22} | {str(metrics_p1[key]):<16} | {str(metrics_p2[key]):<16} | {str(metrics_p3[key]):<16} | {str(metrics_benchmark[key]):<10}")
    print("-" * 96)
    
    print("\n[Asset Allocation Breakdown (Quarter Kelly Scaled / Optimal Weights)]")
    print(f" -> Pipeline 1 Weights : {np.round(weights_p1, 4)}")
    print(f" -> Pipeline 2 Weights : {np.round(weights_p2, 4)}")
    print(f" -> Pipeline 3 Weights : {np.round(weights_p3, 4)}")
    print(f" -> Benchmark Weights  : {np.round(weights_benchmark, 4)}")
    print("\n✨ Demo completed successfully.")