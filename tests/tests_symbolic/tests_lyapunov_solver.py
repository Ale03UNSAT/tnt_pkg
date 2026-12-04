"""Tests for tntlib.symbolic.lyapunov_solver.

Run from the project root with:
    pytest -v tests/tests_symbolic/tests_lyapunov_solver.py
"""

import pytest
import sympy as sp

from tntlib.symbolic.lyapunov_solver import LyapunovSolver
from tntlib.symbolic.correlation_matrix import CorrelationMatrix


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def diagonal_symbolic_problem(n):
    """Build a symbolic problem with a known exact solution."""
    rates = sp.symbols(f"gamma_0:{n}", positive=True, real=True)
    M = sp.diag(*[-rate for rate in rates])

    upper = {}
    D = sp.zeros(n)
    for i in range(n):
        for j in range(i, n):
            value = sp.Symbol(f"d_{i}{j}", real=True)
            upper[i, j] = value
            D[i, j] = value
            D[j, i] = value

    expected = sp.zeros(n)
    for i in range(n):
        for j in range(n):
            expected[i, j] = sp.cancel(D[i, j] / (rates[i] + rates[j]))

    return M, D, expected


# -----------------------------------------------------------------------------
# Construction and validation
# -----------------------------------------------------------------------------

def test_construction_and_dimension():
    solver = LyapunovSolver(sp.diag(-1, -2), sp.eye(2))

    assert solver.dimension == 2
    assert solver.method == "auto"
    assert solver.C is None
    assert solver.method_used is None


def test_rejects_non_square_dynamical_matrix():
    with pytest.raises(ValueError, match="square"):
        LyapunovSolver(sp.Matrix([[1, 2, 3], [4, 5, 6]]), sp.eye(2))


def test_rejects_mismatched_matrix_dimensions():
    with pytest.raises(ValueError, match="identical dimensions"):
        LyapunovSolver(sp.eye(2), sp.eye(3))


def test_rejects_unknown_method():
    with pytest.raises(ValueError, match="method"):
        LyapunovSolver(sp.eye(2), sp.eye(2), method="fast")


# -----------------------------------------------------------------------------
# General symbolic solution: 4x4 and 5x5
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("n", [4, 5])
def test_symbolic_diagonal_systems_have_exact_known_solution(n):
    M, D, expected = diagonal_symbolic_problem(n)

    solver = LyapunovSolver(M, D)
    result = solver.solve()

    assert isinstance(result, CorrelationMatrix)
    assert result.shape == (n, n)
    assert solver.method_used == "general"

    difference = (result.expr - expected).applyfunc(sp.simplify)
    assert difference == sp.zeros(n)
    assert solver.verify()


def test_four_by_four_symbolic_system_with_coupling():
    """Exercise a non-diagonal M, not just independent scalar equations."""
    M = sp.Matrix([
        [-2, 1, 0, 0],
        [0, -3, 1, 0],
        [0, 0, -4, 1],
        [0, 0, 0, -5],
    ])
    D = sp.diag(1, 2, 3, 4)

    solver = LyapunovSolver(M, D, method="general")
    covariance = solver.solve()

    assert covariance.shape == (4, 4)
    assert solver.verify()
    assert solver.residual().expr == sp.zeros(4)


def test_five_by_five_symbolic_system_with_parameters():
    a, b = sp.symbols("a b", positive=True, real=True)
    M = sp.Matrix([
        [-a, 1, 0, 0, 0],
        [0, -b, 1, 0, 0],
        [0, 0, -2, 1, 0],
        [0, 0, 0, -3, 1],
        [0, 0, 0, 0, -4],
    ])
    D = sp.diag(1, 1, 1, 1, 1)

    solver = LyapunovSolver(M, D, method="general")
    covariance = solver.solve()

    assert covariance.shape == (5, 5)
    assert covariance.expr.free_symbols <= {a, b}
    assert solver.verify()


# -----------------------------------------------------------------------------
# Complex-valued systems and vectorization convention
# -----------------------------------------------------------------------------

def test_complex_two_by_two_system():
    M = sp.Matrix([
        [-2, sp.I],
        [0, -3],
    ])
    D = sp.eye(2)

    solver = LyapunovSolver(M, D, method="general")
    covariance = solver.solve()

    assert solver.verify()
    assert covariance.shape == (2, 2)


def test_column_major_vectorization_is_reconstructed_correctly():
    M = sp.diag(-1, -2, -3, -4)
    D = sp.Matrix([
        [1, 2, 3, 4],
        [2, 5, 6, 7],
        [3, 6, 8, 9],
        [4, 7, 9, 10],
    ])

    solver = LyapunovSolver(M, D, method="general")
    covariance = solver.solve()

    expected = sp.Matrix([
        [sp.Rational(1, 2), sp.Rational(2, 3), sp.Rational(3, 4), sp.Rational(4, 5)],
        [sp.Rational(2, 3), sp.Rational(5, 4), sp.Rational(6, 5), sp.Rational(7, 6)],
        [sp.Rational(3, 4), sp.Rational(6, 5), sp.Rational(8, 6), sp.Rational(9, 7)],
        [sp.Rational(4, 5), sp.Rational(7, 6), sp.Rational(9, 7), sp.Rational(10, 8)],
    ])

    assert covariance.expr == expected
    assert solver.verify()


# -----------------------------------------------------------------------------
# Failure modes and solver state
# -----------------------------------------------------------------------------

def test_singular_lyapunov_operator_raises_clear_error():
    # M = 0 makes the Lyapunov operator singular.
    solver = LyapunovSolver(sp.zeros(2), sp.eye(2), method="general")

    with pytest.raises(ValueError, match="could not be solved uniquely"):
        solver.solve()


def test_residual_requires_a_successful_solve():
    solver = LyapunovSolver(sp.diag(-1, -2), sp.eye(2))

    with pytest.raises(RuntimeError, match=r"solve\(\)"):
        solver.residual()


def test_failed_solve_does_not_leave_a_stale_solution():
    solver = LyapunovSolver(sp.diag(-1, -2), sp.eye(2))
    solver.solve()
    assert solver.C is not None

    solver.M = type(solver.M)(sp.zeros(2))
    with pytest.raises(ValueError):
        solver.solve()

    assert solver.C is None
    assert solver.method_used is None
    assert solver.solution is None


# -----------------------------------------------------------------------------
# Restricted 3x3 method remains opt-in
# -----------------------------------------------------------------------------

def test_structured_method_rejects_non_three_by_three_system():
    solver = LyapunovSolver(sp.diag(-1, -2, -3, -4), sp.eye(4),
                            method="structured")

    with pytest.raises(ValueError, match="only for 3x3"):
        solver.solve()
