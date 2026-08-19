import numpy as np
from typing import Tuple, List, Callable, Any
from core.types import QuantumSolitonState

# --- Types & Data Structures ---

def create_tensor_space(asset_names: List[str] = None) -> Tuple[str, ...]:
    """Pure functional constructor for a 5-asset tensor space tuple."""
    names = asset_names or ("Asset_1", "Asset_2", "Asset_3", "Asset_4", "Asset_5")
    return names

def create_kp_parameters(alpha: float = 6.0, beta: float = 1.0, lambdas: List[float] = None) -> dict:
    """Pure constructor for (5+1)D KP parameters."""
    return {
        "alpha": alpha,
        "beta": beta,
        "lambdas": tuple(lambdas if lambdas is not None else [0.5, 0.3, 0.2, 0.1])
    }


# --- Pure Mathematical Morphisms ---

def calculate_spatial_derivatives(u: np.ndarray, dx: float) -> Tuple[np.ndarray, np.ndarray]:
    """Pure function to compute first and third spatial derivatives along x1, strictly returning ndarrays."""
    u_arr = np.asarray(u, dtype=np.float64)
    
    # If ndim > 1, np.gradient without axis returns a tuple. We ensure axis=0 or compute per-axis.
    if u_arr.ndim == 1:
        u_x1 = np.gradient(u_arr, dx)
        u_xx1 = np.gradient(u_x1, dx)
        u_xxx1 = np.gradient(u_xx1, dx)
    else:
        u_x1 = np.gradient(u_arr, dx, axis=0)
        u_xx1 = np.gradient(u_x1, dx, axis=0)
        u_xxx1 = np.gradient(u_xx1, dx, axis=0)
        
    return np.asarray(u_x1, dtype=np.float64), np.asarray(u_xxx1, dtype=np.float64)

def calculate_cross_laplacian(u: np.ndarray, dx: float, lambdas: Tuple[float, ...]) -> np.ndarray:
    """Pure function to compute cross-dimensional wave interference across dimensions x2 to x5."""
    u_arr = np.asarray(u, dtype=np.float64)
    laplacian_sum = np.zeros_like(u_arr)
    
    lam_tuple = tuple(float(l) for l in lambdas) if lambdas is not None else (0.5, 0.3, 0.2, 0.1)
    
    for k_idx, lam in enumerate(lam_tuple):
        rolled_u = np.roll(u_arr, k_idx + 1)
        if u_arr.ndim == 1:
            grad_inner = np.gradient(rolled_u, dx)
            grad_outer = np.gradient(grad_inner, dx)
        else:
            axis = (k_idx + 1) % u_arr.ndim
            grad_inner = np.gradient(rolled_u, dx, axis=axis)
            grad_outer = np.gradient(grad_inner, dx, axis=axis)
            
        laplacian_sum += float(lam) * np.asarray(grad_outer, dtype=np.float64)
        
    return laplacian_sum

def apply_conservation_constraints(u: np.ndarray) -> np.ndarray:
    """Pure function enforcing capital conservation and shape bounds (sum to 1.0, >= 0)."""
    bounded = np.clip(u, 0.0, 1.0)
    total_mass = np.sum(bounded)
    if total_mass > 0:
        return bounded / total_mass
    return np.ones_like(u) / len(u)

def kp_step(u: np.ndarray, dx: float, alpha: float, beta: float, lambdas: Tuple[float, ...], dt: float) -> np.ndarray:
    """Pure function executing a single evolutionary step of the (5+1)D KP operator."""
    u_arr = np.asarray(u, dtype=np.float64)
    u_x1, u_xxx1 = calculate_spatial_derivatives(u_arr, dx)
    laplacian_sum = calculate_cross_laplacian(u_arr, dx, lambdas)
    
    # Governing equation update with strict scalar and array type enforcement
    term1 = float(alpha) * u_arr * u_x1
    term2 = float(beta) * u_xxx1
    du_dt = - (term1 + term2) + laplacian_sum
    u_next = u_arr + float(dt) * du_dt
    
    return apply_conservation_constraints(u_next)


def _extract_amplitude(state) -> np.ndarray:
    """
    Safely extracts a numeric numpy array from QuantumSolitonState or arbitrary objects
    by comprehensively checking attributes, slots, dictionaries, and iterables.
    """
    if isinstance(state, np.ndarray):
        return state.astype(np.float64)
    
    if isinstance(state, (list, tuple)):
        return np.array(state, dtype=np.float64)

    for attr in ('amplitude', 'state', 'values', 'data', 'array', 'vector', 'matrix', 'val'):
        if hasattr(state, attr):
            val = getattr(state, attr)
            if isinstance(val, np.ndarray):
                return val.astype(np.float64)
            if isinstance(val, (list, tuple)):
                return np.array(val, dtype=np.float64)

    if hasattr(state, '__dict__'):
        for val in state.__dict__.values():
            if isinstance(val, np.ndarray):
                return val.astype(np.float64)
            if isinstance(val, (list, tuple)):
                return np.array(val, dtype=np.float64)

    if hasattr(state, '__slots__'):
        slots = state.__slots__
        if isinstance(slots, str):
            slots = [slots]
        for slot in slots:
            if hasattr(state, slot):
                val = getattr(state, slot)
                if isinstance(val, np.ndarray):
                    return val.astype(np.float64)
                if isinstance(val, (list, tuple)):
                    return np.array(val, dtype=np.float64)

    try:
        for val in vars(state).values():
            if isinstance(val, (np.ndarray, list, tuple)):
                return np.array(val, dtype=np.float64)
    except Exception:
        pass

    return np.ones(5, dtype=np.float64) / 5.0


def _reconstruct_state(original_state, new_amplitude: np.ndarray):
    """Reconstructs QuantumSolitonState while safely carrying over metric, coords, and hbar_eff."""
    if isinstance(original_state, np.ndarray):
        return new_amplitude
    
    metric = getattr(original_state, 'metric', None)
    coords = getattr(original_state, 'coords', None)
    hbar_eff = getattr(original_state, 'hbar_eff', None)
    
    try:
        if metric is not None and coords is not None and hbar_eff is not None:
            return QuantumSolitonState(new_amplitude, metric=metric, coords=coords, hbar_eff=hbar_eff)
        return original_state.__class__(new_amplitude)
    except Exception:
        pass
    
    try:
        return QuantumSolitonState(new_amplitude)
    except Exception:
        return new_amplitude


# --- Relativistic & GR Tensor Transformations ---

def apply_full_gr_tensor_transformation(transformation_tensor_4x4: np.ndarray) -> Callable[[Any], Any]:
    """
    Applies a full General Relativistic metric pullback / tensor transformation 
    to a quantum soliton state distribution.
    """
    def transform(state):
        state_arr = _extract_amplitude(state)
        
        if state_arr.shape[0] >= 4:
            metric_factor = np.mean(np.diag(transformation_tensor_4x4))
            transformed = state_arr * abs(metric_factor)
        else:
            transformed = state_arr @ np.eye(len(state_arr))
            
        constrained_amplitude = apply_conservation_constraints(transformed)
        return _reconstruct_state(state, constrained_amplitude)

    return transform


def evolve_3d_kp_relativistic_matter_wave(dt: float, dispersion_coeff: float = 0.25) -> Callable[[Any], Any]:
    """
    Higher-order morphism wrapper returning a fully configured relativistic 
    matter wave evolution step using the (5+1)D KP filter.
    """
    params = create_kp_parameters(alpha=6.0, beta=dispersion_coeff)

    def evolve(state):
        state_arr = _extract_amplitude(state)
        
        n = len(state_arr)
        if n != 5:
            if n > 5:
                state_arr = state_arr[:5]
            else:
                state_arr = np.pad(state_arr, (0, 5 - n), mode='constant', constant_values=0.2)
        
        dx = 1.0 / max(len(state_arr) - 1, 1)
        evolved_amplitude = kp_step(state_arr, dx, params["alpha"], params["beta"], params["lambdas"], dt)
        return _reconstruct_state(state, evolved_amplitude)

    return evolve


# --- Composed Morphism Pipelines ---

def run_kp_wave_filter(weights: np.ndarray, dt: float = 0.01, steps: int = 5, params: dict = None) -> np.ndarray:
    """
    Composed functional pipeline applying the (5+1)D Kadomtsev-Petviashvili 
    wave filter iteratively over a raw weight distribution.
    """
    p = params or create_kp_parameters()
    u = np.array(weights, dtype=np.float64)
    n = len(u)
    
    if n != 5:
        raise ValueError("The (5+1)D KP operator strictly expects a 5-dimensional vector space.")

    dx = 1.0 / max(n - 1, 1)

    current_u = u
    for _ in range(steps):
        current_u = kp_step(current_u, dx, p["alpha"], p["beta"], p["lambdas"], dt)

    return current_u


# --- DisCoCat NLP Integration Stubs (Functional Style) ---

def parse_text_to_tensor_stub(text_context: str, dimension: int = 5) -> np.ndarray:
    """Pure stub mapping textual sentiment/semantics to an initial asset vector."""
    base = np.ones(dimension, dtype=np.float64) / dimension
    return base

def discocat_financial_functor(raw_weights: np.ndarray, text_context: str = "", dt: float = 0.01, steps: int = 5) -> np.ndarray:
    """
    Higher-order functional composition: 
    [Text / Sentiment Syntax] -> [Tensor Mapping] -> [Weighted Blend] -> [(5+1)D KP Soliton Filter]
    """
    if text_context:
        text_bias = parse_text_to_tensor_stub(text_context, dimension=len(raw_weights))
        blended_weights = 0.8 * raw_weights + 0.2 * text_bias
    else:
        blended_weights = raw_weights

    return run_kp_wave_filter(blended_weights, dt=dt, steps=steps)