"""Tests for tntlib.symbolic.correlation_matrix.

Run from the project root:
    pytest -v tests/tests_symbolic/tests_correlation_matrix.py
"""
import pytest
import sympy as sp

from tntlib.symbolic.correlation_matrix import CorrelationMatrix
from tntlib.symbolic.expressions import (
    SymbolicExpression, SymbolicScalar, SymbolicMatrix
)


def test_constructs_square_matrix_and_reports_dimension():
    a, b, c = sp.symbols("a b c")
    matrix = CorrelationMatrix([[a, b], [b, c]])

    assert isinstance(matrix, SymbolicMatrix)
    assert matrix.shape == (2, 2)
    assert matrix.dimension == 2
    assert matrix.name == "Correlation matrix"


def test_custom_name_and_metadata():
    k, mass = sp.symbols("k mass", real=True)
    matrix = CorrelationMatrix(
        [[k**2 + mass, k], [k, mass]],
        name="C(k)",
        variables=[k],
        parameters=[mass],
    )

    assert matrix.name == "C(k)"
    assert matrix.variables == (k,)
    assert matrix.parameters == (mass,)


@pytest.mark.parametrize("bad", [
    [[1, 2, 3], [4, 5, 6]],
    [[1, 2], [3, 4], [5, 6]],
])
def test_rejects_non_square_matrices(bad):
    with pytest.raises(ValueError, match="square"):
        CorrelationMatrix(bad)


@pytest.mark.parametrize("bad", [[], sp.zeros(0, 0)])
def test_rejects_empty_matrices(bad):
    with pytest.raises((ValueError, TypeError)):
        CorrelationMatrix(bad)


def test_structure_factor_returns_explicit_scalar_expression():
    k, gamma = sp.symbols("k gamma", real=True)
    matrix = CorrelationMatrix(
        [[k**2, gamma], [gamma, 1]],
        variables=[k],
        parameters=[gamma],
    )

    diagonal = matrix.structure_factor(0)
    off_diagonal = matrix.structure_factor(0, 1, name="C01")

    assert isinstance(diagonal, SymbolicExpression)
    assert isinstance(off_diagonal, SymbolicExpression)
    assert diagonal.expr == k**2
    assert off_diagonal.expr == gamma
    assert diagonal.name == "Structure factor (0, 0)"
    assert off_diagonal.name == "C01"
    assert diagonal.variables == (k,)
    assert diagonal.parameters == (gamma,)


def test_structure_factor_wraps_abstract_function_entry_as_scalar():
    k, t = sp.symbols("k t", real=True)
    C = sp.Function("C")
    matrix = CorrelationMatrix(
        [[C(k, t), C(-k, t)], [C(k, -t), C(0, t)]],
        variables=[k, t],
    )

    result = matrix.structure_factor(0, 1)

    assert isinstance(result, SymbolicScalar)
    assert result.expr == C(-k, t)
    assert result.name == "Structure factor (0, 1)"
    assert result.variables == (k, t)


def test_structure_factor_accepts_custom_name():
    x = sp.Symbol("x")
    result = CorrelationMatrix([[x]]).structure_factor(0, name="S")

    assert result.name == "S"
    assert result.expr == x


def test_does_not_impose_hermiticity_or_positive_semidefiniteness():
    # These are properties of a particular physical correlation, not
    # unconditional constructor requirements.
    matrix = CorrelationMatrix([[1, 2], [3, -4]])

    assert matrix.expr == sp.Matrix([[1, 2], [3, -4]])


def test_copy_and_operations_preserve_type_and_metadata():
    k, p = sp.symbols("k p")
    matrix = CorrelationMatrix(
        [[k + p, k], [k, p]],
        name="C",
        variables=[k],
        parameters=[p],
    )

    copied = matrix.copy()
    substituted = matrix.sub({p: 1})
    simplified = matrix.simplify()

    # Copying and simplifying preserve the original metadata.
    for result in (copied, simplified):
        assert isinstance(result, CorrelationMatrix)
        assert result.name == "C"
        assert result.variables == (k,)
        assert result.parameters == (p,)

    # Substitution removes p from the expression, so it is no longer
    # part of the resulting parameter metadata.
    assert isinstance(substituted, CorrelationMatrix)
    assert substituted.name == "C"
    assert substituted.variables == (k,)
    assert substituted.parameters == ()
    assert substituted.expr == sp.Matrix([[k + 1, k], [k, 1]])


def test_accepts_generated_abstract_matrix():
    k = sp.Symbol("k")
    matrix = CorrelationMatrix("C", rows=2, cols=2, variables=[k])

    assert matrix.shape == (2, 2)
    assert matrix.dimension == 2
    assert matrix.variables == (k,)
