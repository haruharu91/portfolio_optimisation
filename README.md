# Quantitative Portfolio Optimisation Engine: Multi-Pipeline Soliton & Machine Intelligence Framework

A high-performance, mathematically rigorous quantitative portfolio management engine that blends advanced stochastic control, Random Matrix Theory (RMT), hierarchical graph topology, and genuine pseudo-spectral nonlinear wave dynamics (Kadomtsev-Petviashvili II and I duality).

---

## 🏛️ Architectural Overview

This repository departs from traditional mean-variance optimization by implementing four distinct mathematical pipelines, unified through a performance-weighted ensemble framework:

1. **Pipeline 1: Wavelet Denoising + Evolutionary Genetic Swarm**
   * *Mechanism:* Multi-scale rolling convolution noise filtering combined with an evolutionary meta-heuristic optimizer maximizing non-linear Sharpe ratio trajectories.[cite: 2]
2. **Pipeline 2: Random Matrix Theory (RMT) + Conic Optimization**
   * *Mechanism:* Filters out random noise eigenvalues from the asset correlation structure via the Marchenko-Pastur theorem, passing cleaned covariance matrices into conic risk allocation solvers.[cite: 2]
3. **Pipeline 3: Discrete Wavelet Transform (DWT) + Hierarchical Risk Parity (HRP)**
   * *Mechanism:* Decomposes asset time-series across frequency sub-bands, constructs graph distance matrices, and applies recursive bisection clustering to build shock-resistant allocations.[cite: 2]
4. **Pipeline 4: Dual (2+1)D Kadomtsev-Petviashvili (KP-II & KP-I) Spectral Soliton Model**
   * *Mechanism:* Representing a pioneering application in econophysics, this pipeline maps multi-asset return streams onto a 2D periodic spatial grid[cite: 2] and evolves the underlying fluid-financial field using a dual-regime Fourier pseudo-spectral solver. It runs parallel sign variations—evaluating KP-II for trend persistence (+gamma) and KP-I for transverse instability/crash-focusing detection (-gamma)—yielding a robust alternating-sign series stability score.

---

## 📁 Repository Structure

```text
├── app.py               # Interactive Streamlit web dashboard & visual interface
├── main.py              # Orchestration engine, data stream loading, and dashboard reporting
├── pipelines.py         # Pipeline execution wrappers and metric evaluation logic
├── kp_pipeline.py       # Rigorous dual (2+1)D KP pseudo-spectral solver and field mapper
├── ensemble.py          # Performance-proportional ensemble blending engine
└── requirements.txt     # Core dependencies (numpy, pandas, yfinance, streamlit, plotly)

```

*(Note: Legacy mock implementations and redundant structural folders have been completely purged to ensure an entirely production-ready codebase.)*

---

## 📊 Performance Benchmark Comparison

Running live historical market streams via `yfinance` produces a robust multi-strategy performance breakdown:

* **P1 (GA):** High alpha capture and optimization efficiency via evolutionary search.


* **P2 (RMT):** Statistically cleaned covariance structures eliminating spurious noise.


* **P3 (HRP):** Graph-theoretic diversification protecting against recursive cluster shocks.


* **P4 (KP Soliton Dual-Engine):** A cutting-edge physics-based wave stability and crash-detection model acting as a low-drawdown structural overlay.


* **Ensemble:** Synthesizes performance-weighted blending to capture optimal risk-adjusted returns without relying on artificial volatility leverage.



---

## 🚀 Quick Start Guide

### Prerequisites

Ensure you have Python 3.10+ installed along with the required scientific computing and dashboard libraries:

```bash
pip install numpy pandas yfinance streamlit plotly

```

### Execution

**Option A: Run via Web Dashboard (Recommended)**
Launch the interactive Streamlit interface to view real-time metrics, comparative bar charts, and ensemble-scaled pie charts:

```bash
streamlit run app.py

```

**Option B: Run via Command Line**
Execute the orchestration engine directly to fetch live market streams, run all four pipelines, and print the terminal dashboard:

```bash
python main.py

```

To use synthetic market data instead of live `yfinance` feeds, toggle `USE_SYNTHETIC = True` at the top of `main.py` or check the configuration panel inside `app.py`.

---

## 🛡️ License & Academic Context

Developed as an advanced asset allocation framework demonstrating the pioneering application of nonlinear partial differential equations (Kadomtsev-Petviashvili soliton physics with sign-flipped dual regimes) to financial time-series stability analysis and crash forecasting.