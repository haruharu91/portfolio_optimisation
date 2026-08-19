from __future__ import annotations
import numpy as np
from typing import Optional, List, Tuple


def _create_grid(Nx: int, Ny: int, Lx: float, Ly: float) -> dict:
    """Creates a dictionary representing the spectral grid parameters and matrices."""
    dx = Lx / Nx
    dy = Ly / Ny
    x = np.arange(Nx) * dx
    y = np.arange(Ny) * dy
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_kx = np.where(KX != 0, 1.0 / KX, 0.0)

    kx_max = np.abs(KX).max()
    ky_max = np.abs(KY).max()
    dealias_mask = (np.abs(KX) <= (2.0 / 3.0) * kx_max) & (np.abs(KY) <= (2.0 / 3.0) * ky_max)

    return {
        "Nx": Nx, "Ny": Ny, "Lx": Lx, "Ly": Ly,
        "dx": dx, "dy": dy, "KX": KX, "KY": KY,
        "inv_kx": inv_kx, "dealias_mask": dealias_mask
    }


def _compute_linear_operator(grid: dict, beta: float, gamma: float, regime: str) -> np.ndarray:
    """Computes the linear dispersion operator matrix."""
    sign = 1.0 if regime == "II" else -1.0
    eff_gamma = sign * abs(gamma)
    KX, KY, inv_kx = grid["KX"], grid["KY"], grid["inv_kx"]
    
    L = beta * 1j * KX**3 - eff_gamma * 1j * (KY**2) * inv_kx
    L[KX == 0] = 0.0
    return L


def _nonlinear_rhs_hat(u: np.ndarray, grid: dict, alpha: float) -> np.ndarray:
    """Computes the nonlinear term in Fourier space with dealiasing."""
    u2_hat = np.fft.fft2(u * u) * grid["dealias_mask"]
    return -(alpha / 2.0) * 1j * grid["KX"] * u2_hat


def _solve_step(u: np.ndarray, dt: float, grid: dict, L: np.ndarray, alpha: float) -> np.ndarray:
    """Performs a single pseudo-spectral RK4 step functionally."""
    u_hat = np.fft.fft2(u)
    E2 = np.exp(L * dt / 2.0)
    u_hat = E2 * u_hat

    def N(uh):
        u_phys = np.real(np.fft.ifft2(uh))
        return _nonlinear_rhs_hat(u_phys, grid, alpha)

    k1 = N(u_hat)
    k2 = N(u_hat + 0.5 * dt * k1)
    k3 = N(u_hat + 0.5 * dt * k2)
    k4 = N(u_hat + dt * k3)
    u_hat = u_hat + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    u_hat = E2 * u_hat
    return np.real(np.fft.ifft2(u_hat))


def _evolve_field(u0: np.ndarray, dt: float, n_steps: int, grid: dict, L: np.ndarray, alpha: float) -> np.ndarray:
    """Iterates the evolution steps functionally."""
    u = u0.copy()
    for _ in range(n_steps):
        u = _solve_step(u, dt, grid, L, alpha)
    return u


def _scale_coefficients(returns: np.ndarray) -> Tuple[float, float, float]:
    vol = float(np.std(returns))
    scale = max(0.5, min(3.0, 20.0 * vol))
    return 6.0 * scale, 1.0 * scale, 3.0 * scale


def _embed_assets(returns: np.ndarray, Nx: int, Ny: int) -> np.ndarray:
    T, N = returns.shape
    u0 = np.zeros((Nx, Ny), dtype=np.float64)

    window = min(T, Nx)
    recent = returns[-window:]
    recent = (recent - recent.mean(axis=0)) / (recent.std(axis=0) + 1e-8)

    corr = np.corrcoef(recent.T)
    corr = np.nan_to_num(corr, nan=0.0)

    strip = max(1, Nx // N)
    for i in range(N):
        r0 = i * strip
        r1 = min((i + 1) * strip, Nx)
        if r0 >= Nx:
            break
        path = recent[: r1 - r0, i]
        for j, val in enumerate(path):
            u0[r0 + j, :] += val * 0.8
        avg_c = float(np.mean(np.abs(corr[i])))
        mod = 0.25 * avg_c * np.sin(2 * np.pi * np.arange(Ny) / Ny)
        u0[r0:r1, :] += mod[None, :]

    rms = np.sqrt(np.mean(u0**2)) + 1e-12
    u0 /= rms
    return u0


def _physics_scores(
    evolved: np.ndarray,
    u0: np.ndarray,
    asset_slices: List[Tuple[int, int]],
) -> np.ndarray:
    scores = []
    E0 = np.mean(u0**2) + 1e-12
    E1 = np.mean(evolved**2) + 1e-12
    energy_retention = min(E1 / E0, 2.0)

    for (r0, r1) in asset_slices:
        patch = evolved[r0:r1, :]
        if patch.size == 0:
            scores.append(0.0)
            continue

        amp = np.max(np.abs(patch))
        mean_abs = np.mean(np.abs(patch)) + 1e-12
        peakiness = amp / mean_abs

        gy = np.gradient(patch, axis=1)
        gx = np.gradient(patch, axis=0)
        trans_ratio = (np.mean(gy**2) + 1e-12) / (np.mean(gx**2) + 1e-12)
        transverse_coherence = 1.0 / (1.0 + trans_ratio)

        local_E = np.mean(patch**2)
        energy_score = local_E / (E1 + 1e-12)

        patch_hat = np.fft.fft2(patch)
        power = np.abs(patch_hat) ** 2
        kx = np.abs(np.fft.fftfreq(patch.shape[0]))
        ky = np.abs(np.fft.fftfreq(patch.shape[1]))
        KX, KY = np.meshgrid(kx, ky, indexing="ij")
        high_mask = (KX > 0.35) | (KY > 0.35)
        radiation = power[high_mask].sum() / (power.sum() + 1e-12)
        radiation_penalty = 1.0 / (1.0 + 3.0 * radiation)

        score = (
            0.35 * peakiness
            + 0.30 * transverse_coherence
            + 0.20 * energy_score
            + 0.15 * radiation_penalty
        ) * energy_retention
        scores.append(float(score))

    return np.array(scores)


def run_discocat_kp_pipeline(
    tickers: Optional[List[str]] = None,
    period: str = "2y",
    returns: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Functional Pipeline 4 – Dual KP-II & KP-I Model without classes."""
    if returns is None:
        if tickers is None:
            tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"]
        try:
            import yfinance as yf
            df = yf.download(tickers, period=period, progress=False, multi_level_index=False)
            if "Close" in df:
                df = df["Close"]
            df = df.dropna(thresh=int(len(df) * 0.9), axis=1).ffill().dropna()
            returns = df.pct_change().dropna().to_numpy()
        except Exception:
            rng = np.random.default_rng(42)
            returns = rng.normal(0.0005, 0.015, size=(504, len(tickers)))

    returns = np.asarray(returns, dtype=np.float64)
    if returns.ndim != 2 or returns.shape[1] < 2:
        n = returns.shape[1] if returns.ndim == 2 else 1
        return np.ones(n) / max(n, 1)

    T, num_assets = returns.shape
    clean = returns.copy()
    for j in range(num_assets):
        s = clean[:, j]
        clean[:, j] = 0.7 * np.convolve(s, np.ones(5) / 5, mode="same") + 0.3 * s

    grid = _create_grid(Nx=32, Ny=32, Lx=2 * np.pi, Ly=2 * np.pi)
    alpha, beta, gamma = _scale_coefficients(clean)

    L_ii = _compute_linear_operator(grid, beta, gamma, regime="II")
    L_i = _compute_linear_operator(grid, beta, gamma, regime="I")

    u0 = _embed_assets(clean, grid["Nx"], grid["Ny"])
    dt = 0.008
    n_steps = 30

    evolved_ii = _evolve_field(u0, dt, n_steps, grid, L_ii, alpha)
    evolved_i = _evolve_field(u0, dt, n_steps, grid, L_i, alpha)

    strip = max(1, grid["Nx"] // num_assets)
    slices = [(i * strip, min((i + 1) * strip, grid["Nx"])) for i in range(num_assets)]

    score_ii = _physics_scores(evolved_ii, u0, slices)
    score_i = _physics_scores(evolved_i, u0, slices)

    combined_score = 0.7 * score_ii - 0.3 * score_i

    recent = clean[-min(60, T) :]
    vol = np.std(recent, axis=0) + 1e-6
    inv_vol = 1.0 / vol
    corr = np.corrcoef(recent.T)
    corr = np.nan_to_num(corr, nan=0.0)
    avg_corr = np.mean(np.abs(corr), axis=1)
    risk_penalty = 1.0 + 0.4 * avg_corr

    raw = combined_score * inv_vol / risk_penalty
    raw = np.maximum(raw, 0.0)

    if np.sum(raw) < 1e-12 or np.any(~np.isfinite(raw)):
        weights = np.ones(num_assets) / num_assets
    else:
        s_min, s_max = raw.min(), raw.max()
        if s_max - s_min > 1e-8:
            normed = (raw - s_min) / (s_max - s_min) + 0.3
        else:
            normed = np.ones_like(raw)
        weights = normed / normed.sum()

    return weights


def optimize_pipeline_4(tickers=None, period="2y", returns=None):
    """Entry point alias matching external pipeline callers."""
    return run_discocat_kp_pipeline(tickers=tickers, period=period, returns=returns)