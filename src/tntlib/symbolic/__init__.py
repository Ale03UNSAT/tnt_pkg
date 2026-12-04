
"""
Symbolic computation tools for scientific physics.

Public modules
--------------
expressions
    Generic symbolic expressions, vectors, matrices and collections.
propagator
    Scalar, vector and matrix propagators and symmetry rewriting.
noise
    Scalar and vector-valued symbolic noise fields.
wick_engine
    Gaussian Wick-contraction engine.
dynamical_matrix, noise_variance, correlation_matrix
    Physics-specific symbolic matrix objects.
lyapunov_solver
    Symbolic solver for the continuous Lyapunov equation.
"""

from .expressions import (
    SymbolicObject,
    SymbolicExpression,
    SymbolicVector,
    SymbolicMatrix,
    SymbolicSet,
    SeriesResult,
    unwrap,
)

from .propagator import (
    Propagator,
    PropagatorSymmetry,
    PropagatorSimplifier,
)

from .noise import Noise
from .wick_engine import WickEngine

from .dynamical_matrix import DynamicalMatrix
from .noise_variance import NoiseVariance
from .correlation_matrix import CorrelationMatrix

from .lyapunov_solver import LyapunovSolver


# Backward-compatible public alias.
SymbolicPropagator = Propagator


__all__ = [
    # Generic symbolic infrastructure
    "SymbolicObject",
    "SymbolicExpression",
    "SymbolicVector",
    "SymbolicMatrix",
    "SymbolicSet",
    "SeriesResult",
    "unwrap",

    # Propagators
    "Propagator",
    "SymbolicPropagator",
    "PropagatorSymmetry",
    "PropagatorSimplifier",

    # Noise and Wick engine
    "Noise",
    "WickEngine",

    # Physics-specific matrices
    "DynamicalMatrix",
    "NoiseVariance",
    "CorrelationMatrix",

    # Solvers
    "LyapunovSolver",
]
