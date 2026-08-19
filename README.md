# Institutional Quantitative Portfolio Optimisation Engine

An advanced, modular quantitative portfolio optimisation and risk-budgeting engine designed to solve the fatal flaws of traditional Mean-Variance Optimisation (MVO)—namely, covariance matrix inversion failures, sampling noise sensitivity, and asset weight instability.

By combining multi-scale signal processing (Wavelets), Random Matrix Theory (RMT), evolutionary genetic search, graph-theoretic Hierarchical Risk Parity (HRP), and **(3+1)D relativistic soliton field physics**, this framework systematically extracts alpha from equity streams while enforcing strict institutional risk governance.

---

## 📊 Empirical Performance Dashboard[cite: 3]

Backtest Parameters: 500 trading days (2-year rolling window) across US Mega-Cap Equities (`AAPL`, `MSFT`, `GOOGL`, `AMZN`, `NVDA`, `META`). All active strategies incorporate an institutional **Quarter Kelly ($0.25\times$) risk overlay** and a performance-proportional ensemble weighting model[cite: 3].

| Strategy Metric | Pipeline 1 (GA) | Pipeline 2 (RMT) | Pipeline 3 (HRP) | Pipeline 4 (KP Soliton) | Performance Ensemble | Benchmark (1/N) |
| --- | --- | --- | --- | --- | --- | --- |
| **Total Return** | **91.70%**[cite: 4] | **89.05%**[cite: 3] | 49.56%[cite: 3] | 58.64%[cite: 3] | **76.04%**[cite: 4] | 51.62%[cite: 3] |
| **Annualised Volatility** | 0.2690[cite: 4] | 0.2666[cite: 3] | **0.2345**[cite: 3] | 0.2503[cite: 3] | 0.2518[cite: 4] | 0.2477[cite: 3] |
| **Sharpe Ratio** | **1.3535**[cite: 4] | **1.3373**[cite: 3] | 0.9819[cite: 3] | 1.0540[cite: 3] | **1.2575**[cite: 4] | 0.9700[cite: 3] |
| **Maximum Drawdown** | -0.2823[cite: 4] | -0.2775[cite: 3] | **-0.2486**[cite: 3] | -0.2736[cite: 3] | -0.2671[cite: 4] | -0.2512[cite: 3] |

---

## 🏗️ Modular Architecture & Core Pipelines

The codebase is structured into a clean, production-ready architecture separating execution orchestrators, core quantitative routines, and relativistic field physics layers[cite: 3].

```text
├── main.py           # Core orchestrator script (Animated execution loops & reporting)
├── pipelines.py      # Core quantitative algorithms (P1, P2, P3, P4 wrapper)
├── kp_pipeline.py    # (3+1)D Relativistic Soliton Wave Model (Pipeline 4 implementation)
├── ensemble.py       # Performance-proportional multi-strategy risk blending
├── core/             # Relativistic field physics engine & DisCoCat topology
│   ├── types.py      # Spacetime metrics and quantum soliton data structures
│   ├── morphisms.py  # Kadomtsev-Petviashvili operators & wave meshgrid filters
│   └── discocat_soliton.py # String diagram topology and tensor evaluators
├── requirements.txt  # Project dependencies
└── README.md         # Investment memo & documentation

```

### 1. Pipeline 1: Wavelet Proxy Denoising + Genetic Swarm

* **Mechanism:** Applies multi-scale rolling convolution filters to strip high-frequency noise from return streams, followed by an evolutionary stochastic search (Genetic Algorithm) optimising asset weights directly against a non-linear Sharpe ratio fitness landscape.


* **Profile:** High-alpha capture; dynamically concentrates weight into secular momentum leaders.



### 2. Pipeline 2: Random Matrix Theory (RMT) + Conic Optimisation

* **Mechanism:** Leverages the *Marchenko-Pastur theorem* to mathematically isolate true economic correlation factors from random matrix noise, feeding clean inputs into a convex risk-budgeting optimiser.


* **Profile:** Balanced mathematical rigour; robust variance distribution with elite risk-adjusted compounding (~1.34 Sharpe).



### 3. Pipeline 3: Discrete Wavelet Transform (DWT) + Hierarchical Risk Parity (HRP)

* **Mechanism:** Decomposes returns into orthogonal frequency sub-bands via true DWT filters, then constructs a graph distance tree using Ward hierarchical clustering. Capital is recursively allocated top-down, **completely bypassing covariance matrix inversion**.


* **Profile:** Defensive capital preservation; successfully suppresses volatility and drawdowns below the passive benchmark.



### 4. Pipeline 4: (3+1)D KP Relativistic Soliton Wave Model

* **Mechanism:** Models asset return streams as an $N$-dimensional spatial manifold evolving through a pseudo-Riemannian spacetime metric via the Kadomtsev-Petviashvili (KP) non-linear wave operator. It integrates inverse-volatility wave coherence and Lorentz transformations to act as a structural shock absorber.


* **Profile:** Low-variance stability anchor; achieves an individual Sharpe ratio of **1.0540**, balancing out the aggressive allocations of momentum models.



### 5. Performance-Weighted Ensemble Layer (`ensemble.py`)

* Blends the probability vectors of all active pipelines dynamically using a **Sharpe-proportional and inverse-volatility weighting model**, ensuring high-conviction alpha engines dictate capital flow while defensive soliton architectures shield against macro regime shifts.



---

## 🔮 Theoretical Justification: Complex Physics in Quantitative Finance

Integrating advanced nonlinear wave physics—specifically concepts derived from Haru's ongoing research into unified soliton field dynamics ([unified-soliton](https://www.google.com/search?q=https://github.com/haruharu91/unified-soliton))—into portfolio management is grounded in the mathematical isomorphism between wave propagation in continuous media and multi-asset price evolution.

### How Soliton Physics Maps to Financial Data

1. **The Asset Universe as an $N$-Dimensional Manifold:** Instead of treating assets as isolated columns in a covariance matrix, Pipeline 4 maps each equity stream into orthogonal spatial dimensions of a tensor grid. A soliton wave packet naturally concentrates its energy density where phase velocities align.


2. **Lorentz Boosts as Volatility Dilation/Contraction:** In relativistic physics, Lorentz transformations dictate how proper time compresses relative to coordinate velocity. In our engine, hyperbolic rotation matrices mix temporal evolution velocity with spatial coordinates to **dilate sustainable return peaks and contract high-variance noise paths**, acting as an organic non-linear filter.


3. **Higher-Order Exponent Prediction:** Rather than evaluating static moving averages or linear returns, the KP operator tracks higher-order spatial gradients (acceleration and jerk) within the wave packet, isolating the precise structural nodes where exponential growth exponents peak.



### The Role of DisCoCat in Tensor Topology

While DisCoCat is famously recognized in quantum natural language processing (QNLP) for parsing grammatical structures into quantum circuits, its underlying mathematics—**monoidal categories and string diagrams**—provides a powerful structural advantage for multi-asset quantitative engines:

1. **Rigorous Compositional Wiring:** Traditional multi-asset models often treat correlation matrices as flat, unstructured blocks of numbers. DisCoCat allows us to define asset interactions, data streams, and tensor transformations as formal string diagrams. This ensures that dimensional operations (like mapping temporal returns into spatial grids) maintain compositional consistency across varying market universes.


2. **Foundational Bridge for Multi-Modal Data:** By representing asset streams as categorical types and physical transformations (such as metric warping and Lorentz boosts) as morphisms, the engine gains a unified mathematical language. This lays the structural groundwork for fusing numerical price-volume tensors with text-based semantic tensors (e.g., earnings reports or news sentiment) without breaking vector space alignments.



---

## 🛡️ Risk Governance: The Quarter Kelly Overlay

Full Kelly allocations ($f^* = \Sigma^{-1} \mu$) maximise long-term geometric growth theoretically, but minor estimation errors result in over-betting and catastrophic drawdowns.

To safeguard capital, all pipeline weight vectors are scaled via a mandatory **Quarter Kelly scalar ($0.25\times$):**

$$w_{\text{live}} = 0.25 \times w_{\text{optimal}}$$

This acts as a structural shock absorber during macro regime shifts while preserving the core Sharpe efficiency of the underlying mathematical models.

---

## 🚀 Installation & Quick Start

1. Clone or download the repository into your local workspace.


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


Toggle between synthetic testing and live `yfinance` streams directly in `main.py`:

```python
USE_SYNTHETIC = False  # Set to True for offline/synthetic testing

```

5. **Execute the Engine:**


```bash
python main.py

```