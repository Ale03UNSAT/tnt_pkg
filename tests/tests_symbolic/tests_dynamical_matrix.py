"""Tests for tntlib.symbolic.dynamical_matrix.

Run from the project root:
    pytest -v tests/tests_symbolic/tests_dynamical_matrix.py
"""
import pytest
import sympy as sp

from tntlib.symbolic.dynamical_matrix import DynamicalMatrix
from tntlib.symbolic.expressions import SymbolicMatrix


def test_constructs_from_explicit_square_matrix():
    k, gamma = sp.symbols("k gamma", real=True)
    matrix = DynamicalMatrix([[-gamma, k], [-k, -2*gamma]])

    assert isinstance(matrix, SymbolicMatrix)
    assert matrix.shape == (2, 2)
    assert matrix.dimension == 2
    assert matrix.name == "Dynamical matrix"
    assert matrix.expr == sp.Matrix([[-gamma, k], [-k, -2*gamma]])


def test_custom_name_and_metadata_are_preserved():
    k, gamma = sp.symbols("k gamma", real=True)
    matrix = DynamicalMatrix(
        [[-gamma, k], [0, -gamma]],
        name="A(k)",
        variables=[k],
        parameters=[gamma],
    )

    assert matrix.name == "A(k)"
    assert matrix.variables == (k,)
    assert matrix.parameters == (gamma,)


def test_accepts_generated_abstract_matrix():
    k, t = sp.symbols("k t", real=True)
    matrix = DynamicalMatrix("A", rows=2, cols=2, variables=[k, t])

    assert matrix.shape == (2, 2)
    assert matrix.dimension == 2
    assert matrix.variables == (k, t)
    # Generated entries are separate functions named A_00, A_01, ...
    assert all(
        entry.func.__name__ == f"A_{i}{j}"
        for i in range(2)
        for j in range(2)
        for entry in [matrix.expr[i, j]]
    )


@pytest.mark.parametrize("bad", [
    [[1, 2, 3], [4, 5, 6]],
    [[1, 2], [3, 4], [5, 6]],
])
def test_rejects_non_square_matrices(bad):
    with pytest.raises(ValueError, match="square"):
        DynamicalMatrix(bad)


@pytest.mark.parametrize("bad", [[], sp.zeros(0, 0)])
def test_rejects_empty_matrices(bad):
    with pytest.raises((ValueError, TypeError)):
        DynamicalMatrix(bad)


def test_accepts_unstable_and_complex_matrices_without_physics_assumptions():
    z = sp.Symbol("z")
    matrix = DynamicalMatrix([[1, sp.I], [z, -2]])

    assert matrix.expr[0, 0] == 1
    assert matrix.expr[0, 1] == sp.I
    assert matrix.dimension == 2


def test_copy_and_symbolic_operations_preserve_subclass_and_metadata():
    k, gamma = sp.symbols("k gamma", real=True)
    matrix = DynamicalMatrix(
        [[-gamma, k], [0, -gamma]],
        name="A",
        variables=[k],
        parameters=[gamma],
    )

    copied = matrix.copy()
    shifted = matrix.sub({k: 0})
    simplified = matrix.simplify()

    for result in (copied, shifted, simplified):
        assert isinstance(result, DynamicalMatrix)
        assert result.name == "A"
        assert result.parameters == (gamma,)

    assert copied.variables == (k,)
    assert simplified.variables == (k,)
    # Substitution removes a symbol from metadata when it no longer occurs.
    assert shifted.variables == ()
    assert shifted.expr == sp.diag(-gamma, -gamma)


def test_matrix_algebra_does_not_change_dimension():
    matrix = DynamicalMatrix([[-1, 0], [0, -2]])
    result = matrix + sp.eye(2)

    assert isinstance(result, DynamicalMatrix)
    assert result.dimension == 2
    assert result.expr == sp.diag(0, -1)


def test_rejects_incompatible_generated_shape():
    with pytest.raises((ValueError, TypeError)):
        DynamicalMatrix("A", rows=2, cols=3)
