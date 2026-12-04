"""Tests for tntlib.symbolic.correlation_matrix.

Run from the project root with:
    pytest -v tests/tests_symbolic/tests_correlation_matrix.py
"""

import pytest
import sympy as sp

from tntlib.symbolic.correlation_matrix import CorrelationMatrix
from tntlib.symbolic.expressions import SymbolicExpression, SymbolicMatrix


@pytest.fixture
def symbols():
    return sp.symbols("x y z", real=True)


# Construction and validation

def test_construction_from_sympy_matrix():
    source = sp.Matrix([[1, 2], [3, 4]])
    matrix = CorrelationMatrix(source)

    assert isinstance(matrix, CorrelationMatrix)
    assert matrix.expr == source
    assert matrix.shape == (2, 2)
    assert matrix.dimension == 2


def test_construction_from_nested_lists():
    matrix = CorrelationMatrix([[1, 2], [3, 4]], name="C")

    assert matrix.expr == sp.Matrix([[1, 2], [3, 4]])
    assert matrix.name == "C"


def test_construction_from_symbolic_matrix():
    source = SymbolicMatrix([[1, 2], [3, 4]], name="source")
    matrix = CorrelationMatrix(source)

    assert isinstance(matrix, CorrelationMatrix)
    assert matrix.expr == source.expr


def test_default_and_custom_names():
    assert CorrelationMatrix(sp.eye(2)).name == "Correlation matrix"
    assert CorrelationMatrix(sp.eye(2), name="C").name == "C"
    assert CorrelationMatrix(sp.eye(2), name="").name == ""


@pytest.mark.parametrize("invalid", [[], [[]]])
def test_empty_matrices_are_rejected(invalid):
    with pytest.raises(ValueError, match="cannot be empty"):
        CorrelationMatrix(invalid)


@pytest.mark.parametrize("invalid", [[[1, 2, 3], [4, 5, 6]], [[1], [2]]])
def test_non_square_matrices_are_rejected(invalid):
    with pytest.raises(ValueError, match="must be square"):
        CorrelationMatrix(invalid)


def test_one_by_one_matrix_is_valid():
    matrix = CorrelationMatrix([[sp.Symbol("c")]])
    assert matrix.dimension == 1


# Metadata

def test_constructor_accepts_variable_and_parameter_metadata(symbols):
    x, y, z = symbols
    matrix = CorrelationMatrix(
        [[x, y], [z, x + y]],
        variables=[x],
        parameters=[y, z],
    )

    assert matrix.variables == (x,)
    assert matrix.parameters == (y, z)
    assert matrix.unclassified_symbols() == ()


def test_constructor_rejects_invalid_or_overlapping_metadata(symbols):
    x, y, z = symbols

    with pytest.raises(ValueError):
        CorrelationMatrix([[x, y], [0, 1]], variables=[z])

    with pytest.raises(ValueError):
        CorrelationMatrix(
            [[x, y], [0, 1]],
            variables=[x],
            parameters=[x],
        )


def test_inherited_metadata_setters_work(symbols):
    x, y, z = symbols
    matrix = CorrelationMatrix([[x, y], [z, 1]])

    assert matrix.set_variables(x) is matrix
    assert matrix.variables == (x,)
    assert set(matrix.parameters) == {y, z}

    matrix.set_parameters(y)
    assert matrix.parameters == (y,)
    assert matrix.variables == (x,)
    assert matrix.unclassified_symbols() == (z,)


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
    ids=["copy", "simplify", "expand", "factor", "transpose",
         "hermitian-transpose", "inverse", "collect"],
)
def test_operations_preserve_type_name_and_metadata(symbols, operation):
    x, y, _ = symbols
    matrix = CorrelationMatrix(
        [[x + y, 0], [0, x - y]],
        name="C",
        variables=[x],
        parameters=[y],
    )

    result = operation(matrix)

    assert isinstance(result, CorrelationMatrix)
    assert result.name == "C"
    assert result.variables == (x,)
    assert result.parameters == (y,)


def test_metadata_is_pruned_when_symbols_disappear(symbols):
    x, y, _ = symbols
    matrix = CorrelationMatrix(
        [[x, 0], [0, y]],
        variables=[x],
        parameters=[y],
    )

    result = matrix.sub({y: 0})
    assert isinstance(result, CorrelationMatrix)
    assert result.variables == (x,)
    assert result.parameters == ()


# Domain-specific API

def test_structure_factor_returns_diagonal_entry_by_default(symbols):
    x, y, _ = symbols
    matrix = CorrelationMatrix([[x, y], [y, x + 1]])

    result = matrix.structure_factor(0)

    assert isinstance(result, SymbolicExpression)
    assert result.expr == x
    assert result.name == "Structure factor (0, 0)"


def test_structure_factor_returns_off_diagonal_entry(symbols):
    x, y, _ = symbols
    matrix = CorrelationMatrix([[x, y], [y, x + 1]])

    result = matrix.structure_factor(0, 1, name="C_xy")

    assert result.expr == y
    assert result.name == "C_xy"


def test_structure_factor_propagates_relevant_metadata(symbols):
    x, y, z = symbols
    matrix = CorrelationMatrix(
        [[x, y], [z, x + y]],
        variables=[x],
        parameters=[y, z],
    )

    diagonal = matrix.structure_factor(0)
    off_diagonal = matrix.structure_factor(0, 1)

    assert diagonal.variables == (x,)
    assert diagonal.parameters == ()
    assert off_diagonal.variables == ()
    assert off_diagonal.parameters == (y,)


def test_structure_factor_invalid_indices_raise(symbols):
    x, _, _ = symbols
    matrix = CorrelationMatrix([[x, 0], [0, x]])

    with pytest.raises((IndexError, ValueError)):
        matrix.structure_factor(2)
    with pytest.raises((IndexError, ValueError)):
        matrix.structure_factor(0, 2)


# Inherited matrix functionality

def test_matrix_dimension_and_basic_linear_algebra():
    matrix = CorrelationMatrix([[1, 2], [3, 4]])

    assert matrix.det.expr == -2
    assert matrix.trace.expr == 5
    assert matrix.inv.expr == sp.Matrix([[-2, 1], [sp.Rational(3, 2), sp.Rational(-1, 2)]])


def test_display_and_latex(capsys):
    matrix = CorrelationMatrix([[1, 2], [3, 4]], name="C")

    assert matrix.display() is matrix
    assert "C" in capsys.readouterr().out
    assert isinstance(matrix.tolatex(), str)
    assert matrix.tolatex()
