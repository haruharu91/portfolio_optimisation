import time
import numpy as np
from pipelines import (
    optimize_pipeline_1, 
    optimize_pipeline_2, 
    optimize_pipeline_3, 
    calculate_metrics
)
from kp_pipeline import optimize_pipeline_4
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
    print("\n" + "=" * 114)
    print(f" 🚀 {title}")
    print("=" * 114)

def simulate_progress(description, duration=0.4):
    print(f"[*] {description}...", end="", flush=True)
    for _ in range(3):
        time.sleep(duration / 3)
        print(".", end="", flush=True)
    print(" [DONE]")

if __name__ == "__main__":
    print_header("QUANTITATIVE PORTFOLIO OPTIMIZATION ENGINE - WITH RELATIVISTIC KP PHYSICS")
    
    tickers_list = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"]
    
    # Phase 1: Data Setup
    if USE_SYNTHETIC:
        market_data = generate_synthetic_market_data()
    else:
        try:
            market_data = load_real_world_data(tickers=tickers_list)
            print(f" -> Real-world dataset loaded successfully. Shape: {market_data.shape}")
        except Exception as e:
            print(f" [!] Error fetching real data: {e}. Falling back to synthetic.")
            market_data = generate_synthetic_market_data()

    # Phase 2: Pipeline Executions
    print_header("Executing Quantitative Optimization Pipelines (Including 3D KP Solitons)")
    
    simulate_progress("Running Pipeline 1 (Wavelet + Genetic Swarm)")
    w1 = optimize_pipeline_1(market_data, generations=20)
    m1 = calculate_metrics(w1, market_data)

    simulate_progress("Running Pipeline 2 (RMT + Conic Optimization)")
    w2 = optimize_pipeline_2(market_data)
    m2 = calculate_metrics(w2, market_data)

    simulate_progress("Running Pipeline 3 (True DWT + HRP)")
    w3 = optimize_pipeline_3(market_data)
    m3 = calculate_metrics(w3, market_data)

    simulate_progress("Running Pipeline 4 ((3+1)D KP Relativistic Soliton Wave Model)")
    w4 = optimize_pipeline_4(tickers=tickers_list)
    m4 = calculate_metrics(w4, market_data)

    # Phase 3: Ensemble & Benchmark Calculation
    simulate_progress("Synthesizing Multi-Strategy Ensemble Weights (P1-P4)")
    w_ensemble = compute_ensemble_weights([w1, w2, w3, w4])
    m_ensemble = calculate_metrics(w_ensemble, market_data)

    num_assets = market_data.shape[1]
    w_benchmark = np.ones(num_assets) / num_assets
    m_benchmark = calculate_metrics(w_benchmark, market_data)

    # Phase 4: Comparative Dashboard
    print_header("INSTITUTIONAL PERFORMANCE BENCHMARK COMPARISON (WITH KP PHYSICS)")
    
    print(f"{'STRATEGY METRIC':<22} | {'P1(GA)':<9} | {'P2(RMT)':<9} | {'P3(HRP)':<9} | {'P4(KP)':<9} | {'ENSEMBLE':<10} | {'BENCH':<9}")
    print("-" * 114)
    for key in m1:
        print(f"{key:<22} | {str(m1[key]):<9} | {str(m2[key]):<9} | {str(m3[key]):<9} | {str(m4[key]):<9} | {str(m_ensemble[key]):<10} | {str(m_benchmark[key]):<9}")
    print("-" * 114)
    
    print("\n[Asset Allocation Breakdown]")
    print(f" -> Pipeline 1 (Wavelet+GA) : {np.round(w1, 4)}")
    print(f" -> Pipeline 2 (RMT+Conic) : {np.round(w2, 4)}")
    print(f" -> Pipeline 3 (DWT+HRP)   : {np.round(w3, 4)}")
    print(f" -> Pipeline 4 ((3+1)D KP) : {np.round(w4, 4)}")
    print(f" -> Ensemble Blended       : {np.round(w_ensemble, 4)}")
    print(f" -> Benchmark (1/N)        : {np.round(w_benchmark, 4)}")
    print("\n✨ Modular physics integration completed successfully.")