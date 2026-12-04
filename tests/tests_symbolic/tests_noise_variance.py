"""Tests for tntlib.symbolic.noise_variance.

Run from the project root with:
    pytest -v tests/tests_symbolic/tests_noise_variance.py
"""

import pytest
import sympy as sp

from tntlib.symbolic.noise_variance import NoiseVariance
from tntlib.symbolic.expressions import SymbolicMatrix


@pytest.fixture
def symbols():
    return sp.symbols("x y z", real=True)


# Construction and validation

def test_construction_from_sympy_matrix():
    source = sp.Matrix([[1, 0], [0, 2]])
    matrix = NoiseVariance(source)

    assert isinstance(matrix, NoiseVariance)
    assert matrix.expr == source
    assert matrix.shape == (2, 2)
    assert matrix.dimension == 2


def test_construction_from_nested_lists():
    matrix = NoiseVariance([[1, 2], [3, 4]], name="D")

    assert matrix.expr == sp.Matrix([[1, 2], [3, 4]])
    assert matrix.name == "D"


def test_construction_from_symbolic_matrix():
    source = SymbolicMatrix([[1, 2], [3, 4]])
    matrix = NoiseVariance(source)

    assert isinstance(matrix, NoiseVariance)
    assert matrix.expr == source.expr


def test_default_and_custom_names():
    assert NoiseVariance(sp.eye(2)).name == "Noise covariance"
    assert NoiseVariance(sp.eye(2), name="D").name == "D"
    assert NoiseVariance(sp.eye(2), name="").name == ""


@pytest.mark.parametrize("invalid", [[], [[]]])
def test_empty_matrices_are_rejected(invalid):
    with pytest.raises(ValueError, match="cannot be empty"):
        NoiseVariance(invalid)


@pytest.mark.parametrize("invalid", [[[1, 2, 3], [4, 5, 6]], [[1], [2]]])
def test_non_square_matrices_are_rejected(invalid):
    with pytest.raises(ValueError, match="must be square"):
        NoiseVariance(invalid)


def test_one_by_one_matrix_is_valid():
    matrix = NoiseVariance([[sp.Symbol("D")]])
    assert matrix.dimension == 1


# Metadata

def test_constructor_accepts_variable_and_parameter_metadata(symbols):
    x, y, z = symbols
    matrix = NoiseVariance(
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
        NoiseVariance([[x, y], [0, 1]], variables=[z])

    with pytest.raises(ValueError):
        NoiseVariance(
            [[x, y], [0, 1]],
            variables=[x],
            parameters=[x],
        )


def test_inherited_metadata_setters_work(symbols):
    x, y, z = symbols
    matrix = NoiseVariance([[x, y], [z, 1]])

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
    matrix = NoiseVariance(
        [[x + y, 0], [0, x - y]],
        name="D",
        variables=[x],
        parameters=[y],
    )

    result = operation(matrix)

    assert isinstance(result, NoiseVariance)
    assert result.name == "D"
    assert result.variables == (x,)
    assert result.parameters == (y,)


def test_metadata_is_pruned_when_symbols_disappear(symbols):
    x, y, _ = symbols
    matrix = NoiseVariance(
        [[x, 0], [0, y]],
        variables=[x],
        parameters=[y],
    )

    result = matrix.sub({y: 0})
    assert isinstance(result, NoiseVariance)
    assert result.variables == (x,)
    assert result.parameters == ()


# Hermiticity diagnostics

def test_is_hermitian_for_hermitian_matrix():
    matrix = NoiseVariance([[2, sp.I], [-sp.I, 3]])

    assert matrix.is_hermitian is True
    assert matrix.check_hermitian() is True


def test_is_hermitian_for_non_hermitian_matrix():
    matrix = NoiseVariance([[1, 2], [0, 1]])

    assert matrix.is_hermitian is False
    assert matrix.check_hermitian() is False


def test_hermiticity_check_simplifies_symbolic_entries():
    x = sp.Symbol("x", real=True)
    matrix = NoiseVariance([
        [1, x**2 - 1],
        [(x - 1)*(x + 1), 2],
    ])

    assert matrix.check_hermitian(simplify=True) is True


def test_hermiticity_check_can_return_unknown():
    z = sp.Symbol("z")
    matrix = NoiseVariance([[z]])

    assert matrix.is_hermitian is None
    assert matrix.check_hermitian() is None


def test_hermiticity_check_without_simplification():
    x = sp.Symbol("x", real=True)
    matrix = NoiseVariance([
        [1, x**2 - 1],
        [(x - 1)*(x + 1), 2],
    ])

    # The two off-diagonal entries are algebraically equal but are not
    # structurally identical until simplification is applied.
    assert matrix.check_hermitian(simplify=False) is None
    assert matrix.check_hermitian(simplify=True) is True


# Positive-semidefiniteness diagnostic

def test_positive_semidefinite_for_positive_diagonal_matrix():
    matrix = NoiseVariance([[1, 0], [0, 2]])

    assert matrix.is_positive_semidefinite is True


def test_positive_semidefinite_for_indefinite_matrix():
    matrix = NoiseVariance([[1, 2], [2, 1]])

    assert matrix.is_positive_semidefinite is False


def test_positive_semidefinite_can_be_unknown_symbolically():
    a = sp.Symbol("a")
    matrix = NoiseVariance([[a]])

    assert matrix.is_positive_semidefinite is None


# Inherited matrix functionality

def test_dimension_determinant_trace_and_inverse():
    matrix = NoiseVariance([[2, 0], [0, 4]])

    assert matrix.dimension == 2
    assert matrix.det.expr == 8
    assert matrix.trace.expr == 6
    assert matrix.inv.expr == sp.Matrix([[sp.Rational(1, 2), 0], [0, sp.Rational(1, 4)]])


def test_display_and_latex(capsys):
    matrix = NoiseVariance([[1, 0], [0, 2]], name="D")

    assert matrix.display() is matrix
    assert "D" in capsys.readouterr().out
    assert isinstance(matrix.tolatex(), str)
    assert matrix.tolatex()
