from typing import Callable, List, Any
import numpy as np
from core.types import QuantumSolitonState
from core.morphisms import evolve_3d_kp_relativistic_matter_wave, apply_full_gr_tensor_transformation

class Ty:
    """Categorical Type (Object) for Monoidal String Diagrams."""
    def __init__(self, name: str = ""):
        self.name = name

    def __matmul__(self, other: 'Ty') -> 'Ty':
        """Tensor product of types (@)"""
        return Ty(f"{self.name}⊗{other.name}" if self.name and other.name else self.name or other.name)

    def __pow__(self, power: int) -> 'Ty':
        """Tensor power for repeated asset dimensions"""
        return Ty(f"{self.name}^{power}")

    def __repr__(self) -> str:
        return f"Ty({self.name})"


class Box:
    """Categorical Box (Morphism) for Monoidal String Diagrams."""
    def __init__(self, name: str, dom: Ty, cod: Ty):
        self.name = name
        self.dom = dom
        self.cod = cod

    def __rshift__(self, other: 'Box') -> 'Box':
        """Sequential composition (>>)"""
        return Box(f"({self.name} >> {other.name})", self.dom, other.cod)

    def __matmul__(self, other: 'Box') -> 'Box':
        """Parallel tensor composition (@)"""
        return Box(f"({self.name} ⊗ {other.name})", Ty(f"{self.dom.name}⊗{other.dom.name}"), Ty(f"{self.cod.name}⊗{other.cod.name}"))

    def __repr__(self) -> str:
        return f"Box('{self.name}', dom={self.dom}, cod={self.cod})"


# Define categorical spaces
asset_space = Ty('AssetSpace')
spacetime_grid = Ty('SpacetimeGrid')


def build_asset_tensor_diagram(num_assets: int) -> Box:
    """
    Builds a rigorous DisCoCat-style string diagram composing asset streams 
    into a unified 3D spacetime manifold tensor network.
    """
    inject_boxes = [Box(f"Asset_{i}", Ty(), asset_space) for i in range(num_assets)]
    
    contract_cod = asset_space ** num_assets
    contract_box = Box("TensorContract", contract_cod, spacetime_grid)
    
    diagram = inject_boxes[0]
    for box in inject_boxes[1:]:
        diagram = diagram @ box
    
    diagram = diagram >> contract_box
    return diagram


def discocat_soliton_evaluator(dt: float, transformation_tensor_4x4: np.ndarray) -> Callable[[Any], Any]:
    """
    DisCoCat Evaluation Functor:
    Takes abstract categorical tensor network diagrams and evaluates them using 
    General Relativistic metric pullbacks and non-linear KP soliton evolution.
    """
    kp_morphism = evolve_3d_kp_relativistic_matter_wave(dt=dt, dispersion_coeff=0.25)
    gr_morphism = apply_full_gr_tensor_transformation(transformation_tensor_4x4)

    def evaluate(state):
        transformed_state = gr_morphism(state)
        evolved_state = kp_morphism(transformed_state)
        return evolved_state

    return evaluate