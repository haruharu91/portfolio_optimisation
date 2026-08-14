import time
import numpy as np
from pipelines import (
    optimize_pipeline_1, 
    optimize_pipeline_2, 
    optimize_pipeline_3, 
    calculate_metrics
)
from ensemble import compute_ensemble_weights

USE_SYNTHETIC = False

def load_real_world_data(tickers=["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"], period="2y"):
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("Please install yfinance first using: pip install yfinance")
    
    print(f"[*] Downloading market data for: {tickers} (Period: {period})...")
    df = yf.download(tickers, period=period, progress=False)["Close"]
    df = df.dropna(thresh=int(len(df) * 0.9), axis=1).ffill().dropna()
    return df.pct_change().dropna().to_numpy()

def generate_synthetic_market_data(num_assets=6, num_periods=504, seed=42):
    np.random.seed(seed)
    return np.random.normal(loc=0.0005, scale=0.015, size=(num_periods, num_assets))

def print_header(title):
    print("\n" + "=" * 102)
    print(f" 🚀 {title}")
    print("=" * 102)

def simulate_progress(description, duration=0.4):
    print(f"[*] {description}...", end="", flush=True)
    for _ in range(3):
        time.sleep(duration / 3)
        print(".", end="", flush=True)
    print(" [DONE]")

if __name__ == "__main__":
    print_header("QUANTITATIVE PORTFOLIO OPTIMIZATION ENGINE - MODULAR ARCHITECTURE")
    
    # Phase 1: Data Setup
    if USE_SYNTHETIC:
        market_data = generate_synthetic_market_data()
    else:
        try:
            market_data = load_real_world_data()
            print(f" -> Real-world dataset loaded successfully. Shape: {market_data.shape}")
        except Exception as e:
            print(f" [!] Error fetching real data: {e}. Falling back to synthetic.")
            market_data = generate_synthetic_market_data()

    # Phase 2: Pipeline Executions
    print_header("Executing Quantitative Optimization Pipelines")
    
    simulate_progress("Running Pipeline 1 (Wavelet + Genetic Swarm)")
    w1 = optimize_pipeline_1(market_data, generations=20)
    m1 = calculate_metrics(w1, market_data)

    simulate_progress("Running Pipeline 2 (RMT + Conic Optimization)")
    w2 = optimize_pipeline_2(market_data)
    m2 = calculate_metrics(w2, market_data)

    simulate_progress("Running Pipeline 3 (True DWT + HRP)")
    w3 = optimize_pipeline_3(market_data)
    m3 = calculate_metrics(w3, market_data)

    # Phase 3: Ensemble & Benchmark Calculation
    simulate_progress("Synthesizing Multi-Strategy Ensemble Weights")
    w_ensemble = compute_ensemble_weights([w1, w2, w3])
    m_ensemble = calculate_metrics(w_ensemble, market_data)

    num_assets = market_data.shape[1]
    w_benchmark = np.ones(num_assets) / num_assets
    m_benchmark = calculate_metrics(w_benchmark, market_data)

    # Phase 4: Comparative Dashboard (Fully Including Ensemble)
    print_header("INSTITUTIONAL PERFORMANCE BENCHMARK COMPARISON")
    
    print(f"{'STRATEGY METRIC':<22} | {'P1 (GA)':<10} | {'P2 (RMT)':<10} | {'P3 (HRP)':<10} | {'ENSEMBLE':<10} | {'BENCHMARK':<10}")
    print("-" * 102)
    for key in m1:
        print(f"{key:<22} | {str(m1[key]):<10} | {str(m2[key]):<10} | {str(m3[key]):<10} | {str(m_ensemble[key]):<10} | {str(m_benchmark[key]):<10}")
    print("-" * 102)
    
    print("\n[Asset Allocation Breakdown]")
    print(f" -> Pipeline 1 Weights : {np.round(w1, 4)}")
    print(f" -> Pipeline 2 Weights : {np.round(w2, 4)}")
    print(f" -> Pipeline 3 Weights : {np.round(w3, 4)}")
    print(f" -> Ensemble Weights   : {np.round(w_ensemble, 4)}")
    print(f" -> Benchmark Weights  : {np.round(w_benchmark, 4)}")
    print("\n✨ Modular execution completed successfully.")