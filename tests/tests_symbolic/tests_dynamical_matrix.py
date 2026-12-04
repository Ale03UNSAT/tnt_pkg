"""Tests for tntlib.symbolic.dynamical_matrix.

Run from the project root with:
    pytest -v tests/tests_symbolic/tests_dynamical_matrix.py
"""

import numpy as np
import pytest
import sympy as sp

from tntlib.symbolic.dynamical_matrix import DynamicalMatrix
from tntlib.symbolic.expressions import SymbolicMatrix, SymbolicExpression, SymbolicVector


@pytest.fixture
def symbols():
    x, y, z = sp.symbols("x y z", real=True)
    return x, y, z


# -----------------------------------------------------------------------------
# Construction and validation
# -----------------------------------------------------------------------------

def test_construction_from_sympy_matrix():
    matrix = sp.Matrix([[1, 2], [3, 4]])
    dynamical = DynamicalMatrix(matrix)

    assert isinstance(dynamical, DynamicalMatrix)
    assert dynamical.expr == matrix
    assert dynamical.shape == (2, 2)
    assert dynamical.dimension == 2


def test_construction_from_nested_lists():
    dynamical = DynamicalMatrix([[1, 2], [3, 4]], name="M")

    assert dynamical.expr == sp.Matrix([[1, 2], [3, 4]])
    assert dynamical.name == "M"


def test_construction_from_symbolic_matrix():
    source = SymbolicMatrix([[1, 2], [3, 4]], name="source")
    dynamical = DynamicalMatrix(source)

    assert isinstance(dynamical, DynamicalMatrix)
    assert dynamical.expr == source.expr


def test_default_and_custom_names():
    default = DynamicalMatrix(sp.eye(2))
    custom = DynamicalMatrix(sp.eye(2), name="A")

    assert default.name == "Dynamical matrix"
    assert custom.name == "A"


def test_one_by_one_matrix_is_valid():
    dynamical = DynamicalMatrix([[sp.Symbol("a")]])

    assert dynamical.shape == (1, 1)
    assert dynamical.dimension == 1


@pytest.mark.parametrize(
    "invalid_matrix",
    [
        [[1, 2, 3], [4, 5, 6]],
        [[1], [2], [3]],
    ],
)
def test_non_square_matrices_are_rejected(invalid_matrix):
    with pytest.raises(ValueError, match="must be square"):
        DynamicalMatrix(invalid_matrix)


@pytest.mark.parametrize("empty_matrix", [[], [[]]])
def test_empty_matrices_are_rejected(empty_matrix):
    with pytest.raises(ValueError, match="cannot be empty"):
        DynamicalMatrix(empty_matrix)


# -----------------------------------------------------------------------------
# Variable and parameter metadata
# -----------------------------------------------------------------------------

def test_constructor_accepts_variable_and_parameter_metadata(symbols):
    x, y, z = symbols
    dynamical = DynamicalMatrix(
        [[x, y], [z, x + y]],
        variables=[x],
        parameters=[y, z],
    )

    assert dynamical.variables == (x,)
    assert dynamical.parameters == (y, z)
    assert dynamical.unclassified_symbols() == ()


def test_constructor_rejects_overlapping_metadata(symbols):
    x, y, _ = symbols

    with pytest.raises(ValueError):
        DynamicalMatrix(
            [[x, y], [0, 1]],
            variables=[x],
            parameters=[x],
        )


def test_constructor_rejects_symbols_not_in_matrix(symbols):
    x, y, z = symbols

    with pytest.raises(ValueError):
        DynamicalMatrix([[x, y], [0, 1]], variables=[z])


def test_inherited_metadata_setters_work(symbols):
    x, y, z = symbols
    dynamical = DynamicalMatrix([[x, y], [z, 1]])

    assert dynamical.set_variables(x) is dynamical
    assert dynamical.variables == (x,)
    assert set(dynamical.parameters) == {y, z}

    dynamical.set_parameters(y)
    assert dynamical.parameters == (y,)
    assert dynamical.variables == (x,)
    assert dynamical.unclassified_symbols() == (z,)


# -----------------------------------------------------------------------------
# Type and metadata preservation
# -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "operation",
    [
        lambda matrix: matrix.copy(),
        lambda matrix: matrix.simplify(),
        lambda matrix: matrix.expand(),
        lambda matrix: matrix.factor(),
        lambda matrix: matrix.T,
        lambda matrix: matrix.H,
        lambda matrix: matrix.inv,
        lambda matrix: matrix.collect(),
    ],
    ids=[
        "copy",
        "simplify",
        "expand",
        "factor",
        "transpose",
        "hermitian-transpose",
        "inverse",
        "collect",
    ],
)
def test_matrix_operations_preserve_dynamical_matrix_type_and_metadata(
    symbols, operation
):
    x, y, _ = symbols
    matrix = DynamicalMatrix(
        [[x + y, 0], [0, x - y]],
        name="M",
        variables=[x],
        parameters=[y],
    )

    result = operation(matrix)

    assert isinstance(result, DynamicalMatrix)
    assert result.name == "M"
    assert result.variables == (x,)
    assert result.parameters == (y,)


def test_metadata_is_pruned_when_symbols_disappear(symbols):
    x, y, _ = symbols
    matrix = DynamicalMatrix(
        [[x, 0], [0, y]],
        variables=[x],
        parameters=[y],
    )

    result = matrix.sub({y: 0})

    assert isinstance(result, DynamicalMatrix)
    assert result.variables == (x,)
    assert result.parameters == ()


def test_copy_is_independent_of_original():
    matrix = DynamicalMatrix([[1, 2], [3, 4]], name="M")
    copied = matrix.copy()

    copied[0, 0] = 99

    assert matrix.expr[0, 0] == 1
    assert copied.expr[0, 0] == 99


# -----------------------------------------------------------------------------
# Matrix properties and inherited linear algebra
# -----------------------------------------------------------------------------

def test_dimension_tracks_matrix_size():
    for dimension in (1, 2, 3, 5):
        matrix = DynamicalMatrix(sp.eye(dimension))
        assert matrix.dimension == dimension


def test_determinant_trace_and_inverse(symbols):
    x, y, _, = symbols
    matrix = DynamicalMatrix([[x, 0], [0, y]])

    assert matrix.det.expr == x * y
    assert matrix.trace.expr == x + y
    assert matrix.inv.expr == sp.Matrix([[1 / x, 0], [0, 1 / y]])
    assert isinstance(matrix.det, SymbolicExpression)
    assert isinstance(matrix.trace, SymbolicExpression)
    assert isinstance(matrix.inv, DynamicalMatrix)


def test_transpose_and_hermitian_transpose(symbols):
    x, y, _ = symbols
    z = sp.Symbol("z")
    matrix = DynamicalMatrix([[x, z + sp.I], [y, 1]])

    assert isinstance(matrix.T, DynamicalMatrix)
    assert isinstance(matrix.H, DynamicalMatrix)
    assert matrix.T.expr == matrix.expr.T
    assert matrix.H.expr == matrix.expr.conjugate().T
    assert matrix.T.dimension == matrix.dimension


def test_matrix_addition_and_scalar_multiplication_preserve_type():
    matrix = DynamicalMatrix([[1, 2], [3, 4]], name="M")

    added = matrix + sp.eye(2)
    scaled = 2 * matrix

    assert isinstance(added, DynamicalMatrix)
    assert isinstance(scaled, DynamicalMatrix)
    assert added.expr == sp.Matrix([[2, 2], [3, 5]])
    assert scaled.expr == 2 * matrix.expr


def test_matrix_matrix_product_uses_generic_symbolic_matrix_result():
    first = DynamicalMatrix([[1, 2], [3, 4]])
    second = DynamicalMatrix([[0, 1], [1, 0]])

    result = first @ second

    # SymbolicMatrix's matrix-product implementation returns the generic
    # SymbolicMatrix wrapper. This test documents the current inherited API.
    assert isinstance(result, SymbolicMatrix)
    assert not isinstance(result, DynamicalMatrix)
    assert result.expr == first.expr * second.expr


def test_nullspace_returns_symbolic_vectors():
    matrix = DynamicalMatrix([[1, 2], [2, 4]])

    nullspace = matrix.nullspace()

    assert len(nullspace) == 1
    assert isinstance(nullspace[0], SymbolicVector)
    assert matrix.expr * nullspace[0].expr == sp.zeros(2, 1)


def test_element_access_returns_symbolic_expression():
    x, y = sp.symbols("x y")
    matrix = DynamicalMatrix([[x, y], [0, 1]])

    entry = matrix.element(0, 1)

    assert isinstance(entry, SymbolicExpression)
    assert entry.expr == y


def test_indexing_and_assignment():
    x = sp.Symbol("x")
    matrix = DynamicalMatrix([[1, 2], [3, 4]])

    assert matrix[0, 1].expr == 2

    matrix[0, 1] = x
    assert matrix.expr[0, 1] == x
    assert matrix[0, 1].expr == x


def test_singular_matrix_inverse_raises():
    matrix = DynamicalMatrix([[1, 2], [2, 4]])

    with pytest.raises((ValueError, ZeroDivisionError, sp.matrices.exceptions.NonInvertibleMatrixError)):
        _ = matrix.inv


# -----------------------------------------------------------------------------
# Numerical conversion
# -----------------------------------------------------------------------------

def test_tonumpy_evaluates_dynamical_matrix(symbols):
    x, y, _ = symbols
    matrix = DynamicalMatrix([[x, y], [y, x]])

    function = matrix.tonumpy()
    result = function(1.0, 2.0)

    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, np.array([[1.0, 2.0], [2.0, 1.0]]))


def test_tonumpy_respects_explicit_variable_order(symbols):
    x, y, _ = symbols
    matrix = DynamicalMatrix([[x + y, x - y], [x * y, x / y]])

    function = matrix.tonumpy(variables=[y, x])
    result = function(2.0, 6.0)

    np.testing.assert_allclose(
        result,
        np.array([[8.0, 4.0], [12.0, 3.0]]),
    )


# -----------------------------------------------------------------------------
# Representation and display
# -----------------------------------------------------------------------------

def test_display_and_latex_are_inherited(capsys):
    matrix = DynamicalMatrix([[1, 2], [3, 4]], name="M")

    assert matrix.display() is matrix
    assert "M" in capsys.readouterr().out

    latex = matrix.tolatex()
    assert isinstance(latex, str)
    assert latex
