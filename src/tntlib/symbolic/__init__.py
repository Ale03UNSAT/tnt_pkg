"""
Symbolic computation tools for scientific physics.

Public modules
--------------
expressions
    Generic symbolic expressions, scalar/vector/matrix fields and collections.
propagator
    Scalar, vector and matrix propagators with explicitly registered symmetries.
noise_field
    Scalar and vector-valued symbolic Gaussian noise fields.
noise_covariance
    Symbolic covariance matrices associated with noise fields.
wick_engine
    Gaussian Wick-contraction engine.
dynamical_matrix, correlation_matrix
    Physics-specific symbolic matrix objects.
lyapunov_solver
    Symbolic solver for the continuous Lyapunov equation.
"""

from .expressions import (
    SymbolicExpression,
    SymbolicScalar,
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

from .noise_field import NoiseField
from .noise_covariance import NoiseCovariance
from .wick_engine import WickEngine

from .dynamical_matrix import DynamicalMatrix
from .correlation_matrix import CorrelationMatrix

from .lyapunov_solver import LyapunovSolver


__all__ = [
    # Generic symbolic infrastructure
    "SymbolicExpression",
    "SymbolicScalar",
    "SymbolicVector",
    "SymbolicMatrix",
    "SymbolicSet",
    "SeriesResult",
    "unwrap",

    # Propagators
    "Propagator",
    "PropagatorSymmetry",
    "PropagatorSimplifier",

    # Noise and Wick engine
    "NoiseField",
    "NoiseCovariance",
    "WickEngine",

    # Physics-specific matrices
    "DynamicalMatrix",
    "CorrelationMatrix",

    # Solvers
    "LyapunovSolver",
]
