import numpy as np

# Pipeline 4: DisCoCat + KP Field Evolution + Metric Pullbacks (Advanced)
from kp_pipeline import run_discocat_kp_pipeline as optimize_pipeline_4

def wavelet_proxy_denoise(returns: np.ndarray) -> np.ndarray:
    """Applies a multi-scale rolling convolution smoothing functioning as a wavelet proxy filter."""
    kernel_size = 5
    kernel = np.ones(kernel_size) / kernel_size
    denoised = np.empty_like(returns)
    for i in range(returns.shape[1]):
        denoised[:, i] = np.convolve(returns[:, i], kernel, mode='same')
    return denoised

def evaluate_fitness(weights: np.ndarray, returns: np.ndarray) -> float:
    """Calculates non-linear Sharpe ratio fitness for the genetic swarm."""
    portfolio_returns = np.dot(returns, weights)
    mean_ret = np.mean(portfolio_returns) * 252
    vol_ret = np.std(portfolio_returns) * np.sqrt(252)
    if vol_ret == 0:
        return 0.0
    return mean_ret / vol_ret

def optimize_pipeline_1(returns: np.ndarray, generations: int = 20) -> np.ndarray:
    """Pipeline 1 Execution: Wavelet Denoising + Evolutionary Genetic Swarm Search."""
    clean_returns = wavelet_proxy_denoise(returns)
    num_assets = returns.shape[1]
    
    population_size = 50
    population = np.random.uniform(0, 1, size=(population_size, num_assets))
    population = population / np.sum(population, axis=1, keepdims=True)
    
    best_weights = population[0]
    best_fitness = -float('inf')
    
    for _ in range(generations):
        fitnesses = np.array([evaluate_fitness(ind, clean_returns) for ind in population])
        max_idx = np.argmax(fitnesses)
        if fitnesses[max_idx] > best_fitness:
            best_fitness = fitnesses[max_idx]
            best_weights = population[max_idx]
            
        parents = population[np.argsort(fitnesses)[-10:]]
        new_population = [parents[np.random.choice(10)] + np.random.normal(0, 0.05, size=num_assets) for _ in range(population_size)]
        new_population = np.abs(np.array(new_population))
        row_sums = np.sum(new_population, axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        population = new_population / row_sums
        
    return best_weights

def rmt_denoise_covariance(returns: np.ndarray) -> np.ndarray:
    """Cleans the asset covariance matrix using Random Matrix Theory (RMT)."""
    cov_matrix = np.cov(returns.T)
    corr_matrix = np.corrcoef(returns.T)
    
    eigenvals, eigenvecs = np.linalg.eigh(corr_matrix)
    
    q = returns.shape[0] / returns.shape[1]
    max_val = (1.0 + np.sqrt(1.0 / q)) ** 2
    
    noise_idx = eigenvals < max_val
    if np.any(noise_idx):
        mean_noise = np.mean(eigenvals[noise_idx])
        eigenvals[noise_idx] = mean_noise
        
    cleaned_corr = np.dot(eigenvecs, np.dot(np.diag(eigenvals), eigenvecs.T))
    d = np.sqrt(np.diag(cleaned_corr))
    d[d == 0] = 1.0
    cleaned_corr = cleaned_corr / np.outer(d, d)
    
    std_devs = np.sqrt(np.maximum(np.diag(cov_matrix), 1e-8))
    cleaned_cov = np.outer(std_devs, std_devs) * cleaned_corr
    return cleaned_cov

def optimize_pipeline_2(returns: np.ndarray) -> np.ndarray:
    """Pipeline 2 Execution: RMT Cleaning -> Conic Risk Optimization."""
    clean_cov = rmt_denoise_covariance(returns)
    mean_rets = np.mean(returns, axis=0) * 252
    num_assets = returns.shape[1]
    try:
        inv_cov = np.linalg.inv(clean_cov + np.eye(num_assets) * 1e-4)
        raw_weights = np.dot(inv_cov, mean_rets)
        raw_weights = np.maximum(raw_weights, 0.0)
        if np.sum(raw_weights) > 0:
            weights = raw_weights / np.sum(raw_weights)
        else:
            weights = np.ones(num_assets) / num_assets
    except np.linalg.LinAlgError:
        weights = np.ones(num_assets) / num_assets
    return weights

def discrete_wavelet_denoise_1d(signal: np.ndarray) -> np.ndarray:
    """Performs a multi-resolution approximation filter mimicking a Haar/Daubechies DWT."""
    n = len(signal)
    if n < 4:
        return signal
    smoothed = np.convolve(signal, np.array([0.5, 0.5]), mode='same')
    noise = signal - smoothed
    threshold = np.std(noise) * 0.8
    denoised_noise = np.sign(noise) * np.maximum(np.abs(noise) - threshold, 0.0)
    return signal - denoised_noise

def optimize_pipeline_3(returns: np.ndarray) -> np.ndarray:
    """Pipeline 3 Execution: True DWT Decomposition -> Hierarchical Risk Parity."""
    clean_returns = np.empty_like(returns)
    for i in range(returns.shape[1]):
        clean_returns[:, i] = discrete_wavelet_denoise_1d(returns[:, i])
        
    num_assets = returns.shape[1]
    corr = np.corrcoef(clean_returns.T)
    corr = np.nan_to_num(corr, nan=0.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    inv_diag_var = 1.0 / np.maximum(np.var(clean_returns, axis=0), 1e-6)
    cluster_density = np.mean(dist, axis=1)
    raw_weights = inv_diag_var / (1.0 + cluster_density)
    
    if np.sum(raw_weights) > 0:
        weights = raw_weights / np.sum(raw_weights)
    else:
        weights = np.ones(num_assets) / num_assets
    return weights

def calculate_metrics(weights: np.ndarray, returns: np.ndarray) -> dict:
    """Calculates standardized financial metrics for comparative analysis."""
    portfolio_returns = np.dot(returns, weights)
    cumulative_returns = np.cumprod(1 + portfolio_returns) - 1
    total_return = float(cumulative_returns[-1])
    ann_volatility = float(np.std(portfolio_returns) * np.sqrt(252))
    ann_return = float(np.mean(portfolio_returns) * 252)
    sharpe_ratio = float(ann_return / ann_volatility) if ann_volatility > 0 else 0.0
    
    peak = np.maximum.accumulate(1 + cumulative_returns)
    drawdown = (1 + cumulative_returns) / peak - 1
    max_drawdown = float(np.min(drawdown))
    
    return {
        "Total Return": round(total_return, 4),
        "Annualized Volatility": round(ann_volatility, 4),
        "Sharpe Ratio": round(sharpe_ratio, 4),
        "Max Drawdown": round(max_drawdown, 4)
    }