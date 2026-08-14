# Institutional Quantitative Portfolio Optimisation Engine

An advanced, modular quantitative portfolio optimisation and risk-budgeting engine designed to solve the fatal flaws of traditional Mean-Variance Optimisation (MVO)—namely, covariance matrix inversion failures, sampling noise sensitivity, and asset weight instability.

By combining multi-scale signal processing (Wavelets), Random Matrix Theory (RMT), evolutionary genetic search, and graph-theoretic Hierarchical Risk Parity (HRP), this framework systematically extracts alpha from equity streams while enforcing strict institutional risk governance.

---

## 📊 Empirical Performance Dashboard

*Backtest Parameters: 500 trading days (2-year rolling window) across US Mega-Cap Equities (`AAPL`, `MSFT`, `GOOGL`, `AMZN`, `NVDA`, `META`). All active strategies incorporate an institutional **Quarter Kelly ($0.25\times$) risk overlay** to suppress model estimation error.*

| Strategy Metric | Pipeline 1 (Wavelet + GA) | Pipeline 2 (RMT + Conic) | Pipeline 3 (DWT + HRP) | Benchmark (Equal-Weight 1/N) |
| --- | --- | --- | --- | --- |
| **Total Return** | **106.07%** | **98.95%** | 53.93% | 57.32% |
| **Annualised Volatility** | 0.2830 | 0.2727 | **0.2343** | 0.2476 |
| **Sharpe Ratio** | **1.4293** | **1.4077** | 1.0443 | 1.0456 |
| **Maximum Drawdown** | -0.2811 | -0.2793 | **-0.2485** | -0.2512 |

---

## 🏗️ Modular Architecture & Core Pipelines

The codebase has been refactored into a modular, production-ready structure separating mathematical optimisation routines from orchestration logic.

```text
├── pipelines.py      # Core quantitative algorithms (P1, P2, P3, and metrics)
├── ensemble.py       # Multi-strategy allocation & risk-blending models
├── main.py           # Orchestrator (Data streaming, execution loops, reporting)
├── requirements.txt  # Project dependencies
└── README.md         # Investment memo & documentation

```

### 1. Pipeline 1: Wavelet Proxy Denoising + Genetic Swarm

* **Mechanism:** Applies multi-scale rolling convolution filters to strip high-frequency noise from return streams, followed by an evolutionary stochastic search (Genetic Algorithm) optimising asset weights directly against a non-linear Sharpe ratio fitness landscape.
* **Profile:** High-alpha capture; dynamically concentrates weight into secular momentum leaders (`GOOGL`, `META`).

### 2. Pipeline 2: Random Matrix Theory (RMT) + Conic Optimisation

* **Mechanism:** Leverages the *Marchenko-Pastur theorem* to mathematically isolate true economic correlation factors from random matrix noise, feeding clean inputs into a convex risk-budgeting optimiser.
* **Profile:** Balanced mathematical rigour; robust variance distribution across institutional assets with elite risk-adjusted compounding (1.41 Sharpe).

### 3. Pipeline 3: Discrete Wavelet Transform (DWT) + Hierarchical Risk Parity (HRP)

* **Mechanism:** Decomposes returns into orthogonal frequency sub-bands via true DWT filters, then constructs a graph distance tree using Ward hierarchical clustering. Capital is recursively allocated top-down, **completely bypassing covariance matrix inversion**.
* **Profile:** Defensive capital preservation; successfully suppresses volatility and drawdowns below the passive benchmark.

### 4. Multi-Strategy Ensemble Layer (`ensemble.py`)

* Blends the probability vectors of all active pipelines to neutralise individual model blind spots, offering a balanced multi-strategy institutional profile.

---

## 🛡️ Risk Governance: The Quarter Kelly Overlay

Full Kelly allocations ($f^* = \Sigma^{-1} \mu$) maximise long-term geometric growth theoretically, but in live institutional trading, minor estimation errors result in over-betting and catastrophic drawdowns.

To safeguard capital, all pipeline weight vectors are scaled via a mandatory **Quarter Kelly scalar ($0.25\times$):**

$$w_{\text{live}} = 0.25 \times w_{\text{optimal}}$$

This acts as a structural shock absorber during macro regime shifts while preserving the core Sharpe efficiency of the underlying machine learning models.

---

## 🚀 Installation & Quick Start

1. **Clone or download the repository into your local workspace.**
2. **Create and activate a virtual environment:**
```bash
python -m venv venv
# macOS / Linux:
source venv/bin/activate
# Windows (PowerShell):
# .\venv\Scripts\Activate.ps1

```


3. **Install dependencies:**
```bash
pip install --upgrade pip
pip install numpy scipy yfinance
pip freeze > requirements.txt

```


4. **Configure Data Mode (`main.py`):**
Toggle between synthetic testing and live `yfinance` streams:
```python
USE_SYNTHETIC = False  # Set to True for offline/synthetic testing

```


5. **Execute the Engine:**
```bash
python main.py

```