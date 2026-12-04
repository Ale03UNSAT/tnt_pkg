"""Tests for tntlib.symbolic.lyapunov_solver.

Run from the project root:
    pytest -v tests/tests_symbolic/tests_lyapunov_solver.py
"""
import pytest
import sympy as sp

from tntlib.symbolic.lyapunov_solver import LyapunovSolver
from tntlib.symbolic.dynamical_matrix import DynamicalMatrix
from tntlib.symbolic.noise_covariance import NoiseCovariance
from tntlib.symbolic.correlation_matrix import CorrelationMatrix


def test_constructor_normalizes_inputs_and_exposes_dimension():
    M = sp.diag(-1, -2)
    D = sp.eye(2)
    solver = LyapunovSolver(M, D)

    assert isinstance(solver.M, DynamicalMatrix)
    assert isinstance(solver.D, NoiseCovariance)
    assert solver.dimension == 2
    assert solver.method == "general"
    assert solver.C is None
    assert solver.method_used is None


@pytest.mark.parametrize("method", ["general", "ansatz"])
def test_accepts_supported_methods(method):
    solver = LyapunovSolver(sp.diag(-1, -2), sp.eye(2), method=method)
    assert solver.method == method


def test_rejects_unknown_method():
    with pytest.raises(ValueError, match="method"):
        LyapunovSolver(sp.eye(2), sp.eye(2), method="auto")


@pytest.mark.parametrize("M,D,message", [
    (sp.Matrix([[1, 2, 3], [4, 5, 6]]), sp.eye(2), "M must be square"),
    (sp.eye(2), sp.Matrix([[1, 2, 3], [4, 5, 6]]), "D must be square"),
    (sp.eye(2), sp.eye(3), "identical dimensions"),
    (sp.zeros(0, 0), sp.zeros(0, 0), "empty"),
])
def test_constructor_rejects_invalid_matrix_shapes(M, D, message):
    with pytest.raises(ValueError, match=message):
        LyapunovSolver(M, D)


def diagonal_problem(n):
    rates = sp.symbols(f"g0:{n}", positive=True, real=True)
    noise = sp.symbols(f"d0:{n}", real=True)
    M = sp.diag(*[-g for g in rates])
    D = sp.diag(*noise)
    expected = sp.diag(*[noise[i] / (2*rates[i]) for i in range(n)])
    return M, D, expected


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_general_solver_matches_exact_diagonal_solution(n):
    M, D, expected = diagonal_problem(n)
    solver = LyapunovSolver(M, D, method="general")

    result = solver.solve()

    assert isinstance(result, CorrelationMatrix)
    assert result.shape == (n, n)
    assert result.dimension == n
    assert solver.method_used == "general"
    assert (result.expr - expected).applyfunc(sp.simplify) == sp.zeros(n)
    assert solver.verify()


def test_general_solver_handles_nondiagonal_coupled_system():
    M = sp.Matrix([[-2, 1, 0], [0, -3, 1], [0, 0, -4]])
    D = sp.diag(1, 2, 3)
    solver = LyapunovSolver(M, D, method="general")

    result = solver.solve(simplify=True)

    assert result.shape == (3, 3)
    assert solver.verify()
    assert solver.residual().expr.applyfunc(sp.simplify) == sp.zeros(3)


def test_general_solver_handles_complex_dynamical_matrix():
    M = sp.Matrix([[-2, sp.I], [0, -3]])
    D = sp.eye(2)
    solver = LyapunovSolver(M, D, method="general")

    result = solver.solve()

    assert result.shape == (2, 2)
    assert solver.verify()


def test_ansatz_solver_infers_unknowns_and_solves_exactly():
    a, b, c = sp.symbols("a b c", real=True)
    M = sp.diag(-1, -2)
    D = sp.diag(2, 8)
    ansatz = sp.Matrix([[a, 0], [0, c]])
    solver = LyapunovSolver(M, D, method="ansatz", ansatz=ansatz)

    result = solver.solve()

    assert result.expr == sp.diag(1, 2)
    assert solver.solution == {a: 1, c: 2}
    assert solver.method_used == "ansatz"
    assert solver.verify()


def test_ansatz_solver_accepts_explicit_unknown_list():
    a, b, parameter = sp.symbols("a b parameter", real=True)
    M = sp.diag(-1, -2)
    D = sp.diag(2, 8)
    ansatz = [[a, 0], [0, b + parameter]]
    solver = LyapunovSolver(
        M, D, method="ansatz", ansatz=ansatz, unknowns=[a, b]
    )

    result = solver.solve()
    # The ansatz contains b + parameter; solving gives b = 2 - parameter,
    # so the resulting covariance entry is (2 - parameter) + parameter = 2.
    assert result.expr == sp.diag(1, 2)
    assert solver.verify()


def test_ansatz_can_be_supplied_to_solve_for_reuse():
    a, b = sp.symbols("a b", real=True)
    solver = LyapunovSolver(
        sp.diag(-1, -2), sp.diag(2, 8), method="ansatz"
    )

    result = solver.solve(ansatz=[[a, 0], [0, b]], unknowns=[a, b])
    assert result.expr == sp.diag(1, 2)
    assert solver.verify()


def test_ansatz_rejects_wrong_shape_and_missing_unknowns():
    a = sp.Symbol("a")
    solver = LyapunovSolver(
        sp.diag(-1, -2), sp.eye(2), method="ansatz"
    )

    with pytest.raises(ValueError, match="shape"):
        solver.solve(ansatz=[[a]])
    with pytest.raises(ValueError, match="not present"):
        solver.solve(ansatz=sp.eye(2), unknowns=[a])


def test_ansatz_requires_unique_complete_solution():
    a, b = sp.symbols("a b")
    # With M = 0 and D = 0, every diagonal ansatz satisfies the equation:
    # the unknowns are underdetermined, so no unique complete solution exists.
    solver = LyapunovSolver(
        sp.zeros(2), sp.zeros(2), method="ansatz"
    )

    with pytest.raises(ValueError, match="unique solution"):
        solver.solve(ansatz=[[a, 0], [0, b]], unknowns=[a, b])


def test_general_solver_rejects_singular_lyapunov_operator():
    solver = LyapunovSolver(sp.zeros(2), sp.eye(2), method="general")

    with pytest.raises(ValueError, match="could not be solved uniquely"):
        solver.solve()

    assert solver.C is None
    assert solver.method_used is None


def test_residual_requires_successful_solve():
    solver = LyapunovSolver(sp.diag(-1, -2), sp.eye(2))

    with pytest.raises(RuntimeError, match=r"solve\(\)"):
        solver.residual()


def test_failed_resolve_clears_previous_result():
    solver = LyapunovSolver(sp.diag(-1, -2), sp.eye(2), method="general")
    solver.solve()
    assert solver.C is not None

    solver.M = DynamicalMatrix(sp.zeros(2))
    with pytest.raises(ValueError):
        solver.solve()

    assert solver.C is None
    assert solver.solution is None
    assert solver.method_used is None


def test_variable_and_parameter_metadata_propagate_to_solution():
    k, gamma, noise = sp.symbols("k gamma noise", real=True)
    M = DynamicalMatrix(
        [[-gamma - k**2, 0], [0, -2*gamma]],
        variables=[k],
        parameters=[gamma],
    )
    D = NoiseCovariance(
        [[noise, 0], [0, noise]],
        parameters=[noise],
    )

    result = LyapunovSolver(M, D, method="general").solve()

    assert k in result.variables
    assert gamma in result.parameters
    assert noise in result.parameters


def test_verify_can_skip_simplification():
    solver = LyapunovSolver(sp.diag(-1, -2), sp.eye(2), method="general")
    solver.solve()
    assert solver.verify(simplify=False) is True
    assert solver.verify() is True


def test_display_returns_solver(capsys):
    solver = LyapunovSolver(sp.diag(-1, -2), sp.eye(2))
    assert solver.display() is solver
    assert "not solved" in capsys.readouterr().out
