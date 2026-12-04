"""Tests for generic wrappers in tntlib.symbolic.expressions.

Run from the project root:
    pytest -v tests/tests_symbolic/tests_expressions.py
"""
import numpy as np
import pytest
import sympy as sp

from tntlib.symbolic.expressions import (
    unwrap, SymbolicExpression, SymbolicScalar, SymbolicVector,
    SymbolicMatrix, SymbolicSet, SeriesResult
)


@pytest.fixture
def xyz():
    return sp.symbols("x y z", real=True)


def test_unwrap_returns_sympy_expression_and_matrix(xyz):
    x, y, _ = xyz
    wrapped = SymbolicExpression(x + y)
    assert unwrap(wrapped) == x + y
    assert unwrap(sp.Matrix([[x]])) == sp.Matrix([[x]])
    assert sp.sympify(wrapped) == x + y


def test_scalar_expression_metadata_and_validation(xyz):
    x, y, z = xyz
    expression = SymbolicExpression(
        x + y + z, name="f", variables=[x], parameters=[y]
    )

    assert expression.name == "f"
    assert expression.variables == (x,)
    assert expression.parameters == (y,)
    assert expression.unclassified_symbols() == (z,)

    # Declared field arguments are retained as metadata even when an
    # individual explicit expression does not depend on them.
    independent = SymbolicExpression(x + y, variables=[z])
    assert independent.variables == (z,)
    assert independent.symbols == {x, y}
    with pytest.raises(ValueError):
        SymbolicExpression(x + y, variables=[x], parameters=[x])
    with pytest.raises(TypeError):
        SymbolicExpression(x, variables=["x"])


def test_scalar_symbol_group_mutators(xyz):
    x, y, z = xyz
    expression = SymbolicExpression(x + y + z, variables=[x], parameters=[y])

    assert expression.set_variables([z], classify_remaining=False) is expression
    assert expression.variables == (z,)
    assert expression.parameters == (y,)
    assert expression.unclassified_symbols() == (x,)

    expression.set_symbol_groups(variables=[x], parameters=[z])
    assert expression.variables == (x,)
    assert expression.parameters == (z,)
    assert expression.unclassified_symbols() == (y,)

    with pytest.raises(ValueError):
        expression.set_symbol_groups(variables=[x], parameters=[x])


def test_scalar_arithmetic_and_wrapper_type(xyz):
    x, y, _ = xyz
    f = SymbolicExpression(x)
    g = SymbolicExpression(y)

    assert isinstance(f + g, SymbolicExpression)
    assert (f + g).expr == x + y
    assert (f - 2).expr == x - 2
    assert (2 - f).expr == 2 - x
    assert (f * g).expr == x*y
    assert (2 / f).expr == 2/x
    assert (f**2).expr == x**2
    assert (-f).expr == -x


def test_scalar_copy_substitution_simplification_and_metadata(xyz):
    x, y, _ = xyz
    f = SymbolicExpression(
        (x**2 - y**2)/(x-y), name="f", variables=[x], parameters=[y]
    )

    assert f.copy().name == "f"
    assert f.simplify().expr == x + y
    assert f.sub({y: 1}).expr == (x**2 - 1)/(x - 1)
    assert sp.simplify(f.expand().expr - f.expr) == 0
    assert sp.simplify(f.factor().expr - f.expr) == 0
    assert f.copy().variables == (x,)


def test_coefficients_and_collection_order(xyz):
    x, y, _ = xyz
    f = SymbolicExpression(3*x**4 + 2*x**2 + y)

    assert [c.expr for c in f.coeffs(x)] == [3, 0, 2, 0, y]
    assert [c.expr for c in f.coeffs(x, order="ascending")] == [y, 0, 2, 0, 3]
    assert [c.expr for c in f.collect(x, return_coeffs=True)] == [3, 0, 2, 0, y]
    assert sp.expand(f.collect(x).expr - (3*x**4 + 2*x**2 + y)) == 0


def test_coefficients_reject_nonpolynomial_and_invalid_symbols(xyz):
    x, y, _ = xyz
    with pytest.raises(sp.PolynomialError):
        SymbolicExpression(sp.sin(x)).coeffs(x)
    with pytest.raises(ValueError):
        SymbolicExpression(x + 1).coeffs(y)
    with pytest.raises(ValueError):
        SymbolicExpression(x**2).coeffs(x, order="wrong")
    with pytest.raises(TypeError):
        SymbolicExpression(x**2).coeffs("x")


def test_scalar_numpy_conversion_respects_variable_order(xyz):
    x, y, _ = xyz
    f = SymbolicExpression(x + 10*y)
    numerical = f.tonumpy(variables=[y, x])

    assert numerical(2.0, 3.0) == pytest.approx(23.0)


def test_series_expansion_and_coefficient_container(xyz):
    x, _, _ = xyz
    result = SymbolicExpression(sp.exp(x)).series(x, point=0, order=4)

    assert isinstance(result, SeriesResult)
    assert isinstance(result.expanded, SymbolicExpression)
    assert isinstance(result.coefficients, SymbolicSet)
    assert sp.expand(result.expanded.expr - (1 + x + x**2/2 + x**3/6)) == 0
    assert result.coefficients.expr == {
        0: sp.Integer(1), 1: sp.Integer(1),
        2: sp.Rational(1, 2), 3: sp.Rational(1, 6)
    }
    assert result.variable == x
    assert result.point == 0
    assert result.order == 4


def test_series_about_nonzero_point_and_infinity(xyz):
    x, _, _ = xyz
    finite = SymbolicExpression(sp.exp(x)).series(x, point=1, order=3)
    assert sp.simplify(
        finite.expanded.expr - sp.E*(1 + (x-1) + (x-1)**2/2)
    ) == 0

    infinity = SymbolicExpression(1/(1+x)).series(x, point=sp.oo, order=4)
    assert sp.simplify(infinity.expanded.expr - (1/x - 1/x**2 + 1/x**3)) == 0


def test_symbolic_scalar_series_uses_series_result_container(xyz):
    x, _, _ = xyz
    field = SymbolicScalar(sp.exp(x), variables=[x])
    result = field.series(x, point=0, order=3)

    assert isinstance(result, SeriesResult)
    assert sp.expand(result.expanded.expr - (1 + x + x**2/2)) == 0


def test_series_rejects_invalid_variable_and_order(xyz):
    x, _, _ = xyz
    f = SymbolicExpression(sp.exp(x))
    with pytest.raises(TypeError):
        f.series(x + 1)
    with pytest.raises(ValueError):
        f.series(x, order=0)
    with pytest.raises(ValueError):
        f.series(x, order=True)


def test_symbolic_vector_geometry_indexing_and_component_access(xyz):
    x, y, _ = xyz
    vector = SymbolicVector([x, y])

    assert vector.shape == (2, 1)
    assert vector.dimension == 2
    assert vector[0].expr == x
    assert vector[-1].expr == y
    assert vector[0, 0].expr == x
    assert vector.T.shape == (1, 2)


def test_vector_accepts_row_and_numpy_inputs(xyz):
    x, y, _ = xyz
    assert SymbolicVector(sp.Matrix([[x, y]])).expr == sp.Matrix([x, y])
    assert SymbolicVector(np.array([x, y], dtype=object)).expr == sp.Matrix([x, y])


def test_vector_operations_and_inner_product(xyz):
    x, y, z = xyz
    vector = SymbolicVector([x, y])
    other = SymbolicVector([1, 2])

    assert (vector + other).expr == sp.Matrix([x+1, y+2])
    assert (vector - other).expr == sp.Matrix([x-1, y-2])
    assert vector.inner(other).expr == x + 2*y
    assert vector.dot(other).expr == x + 2*y
    assert vector.norm().expr == sp.sqrt(x**2 + y**2)


def test_vector_normalization_and_dimension_validation():
    vector = SymbolicVector([3, 4])
    assert vector.normalized().expr == sp.Matrix([sp.Rational(3,5), sp.Rational(4,5)])
    assert vector.expr == sp.Matrix([3, 4])
    with pytest.raises(ValueError):
        vector.inner([1, 2, 3])


def test_symbolic_matrix_shape_transpose_hermitian_and_elements(xyz):
    x, y, _ = xyz
    matrix = SymbolicMatrix([[x, sp.I], [y, 2]])

    assert matrix.shape == (2, 2)
    assert matrix.T.expr == sp.Matrix([[x, y], [sp.I, 2]])
    assert matrix.H.expr == sp.Matrix([[x, y], [-sp.I, 2]])
    assert matrix.element(0, 1).expr == sp.I
    assert matrix.det.expr == 2*x - sp.I*y
    assert matrix.trace.expr == x + 2


def test_matrix_slicing_and_diagonal(xyz):
    x, y, _ = xyz
    matrix = SymbolicMatrix([[x, 1], [2, y]])

    assert matrix[:, 0].shape == (2, 1)
    assert matrix[0, :].shape == (1, 2)
    assert matrix.diagonal().expr == {0: x, 1: y}


def test_matrix_inverse_and_numpy_conversion(xyz):
    x, y, _ = xyz
    matrix = SymbolicMatrix([[x, 0], [0, y]])

    assert matrix.inv.expr == sp.diag(1/x, 1/y)
    numerical = matrix.tonumpy(variables=[x, y])
    np.testing.assert_allclose(numerical(2, 4), np.diag([2, 4]))


def test_symbolic_set_mapping_operations(xyz):
    x, y, _ = xyz
    collection = SymbolicSet({"a": x + 1, "b": y**2}, name="coeffs")

    assert len(collection) == 2
    assert list(collection) == ["a", "b"]
    assert collection["a"].expr == x + 1
    assert collection.keys() == {"a", "b"}
    assert collection.sub({x: 2})["a"].expr == 3
    assert collection.simplify()["b"].expr == y**2
    assert collection.group_by(x)["a"].expr == x + 1
    assert collection.symbols == {x, y}


def test_symbolic_set_group_by_collects_present_symbols_and_preserves_other_entries(xyz):
    x, y, _ = xyz
    collection = SymbolicSet({
        "polynomial": 3*x**2 + 2*x + 1,
        "independent": y + 1,
    }, name="terms")

    grouped = collection.group_by(x)

    assert isinstance(grouped["polynomial"], SymbolicExpression)
    assert sp.simplify(grouped["polynomial"].expr - (3*x**2 + 2*x + 1)) == 0
    assert grouped["independent"].expr == y + 1
    assert list(grouped) == ["polynomial", "independent"]
    assert grouped.name == "terms"


def test_symbolic_set_numpy_latex_and_empty_collection(xyz):
    x, _, _ = xyz
    collection = SymbolicSet({0: x, 1: x**2})

    functions = collection.tonumpy(variables=[x])
    assert functions[0](3) == 3
    assert functions[1](3) == 9
    assert set(collection.tolatex()) == {0, 1}
    assert SymbolicSet({}).symbols == set()


def test_display_methods_return_self_and_respect_geometry(capsys, xyz):
    x, y, _ = xyz

    scalar = SymbolicScalar(x)
    vector = SymbolicVector([x, y])
    matrix = SymbolicMatrix([[x, y], [0, 1]])
    collection = SymbolicSet({"x": x})

    for obj in (SymbolicExpression(x), scalar, vector, matrix, collection):
        assert obj.display() is obj

    output = capsys.readouterr().out
    assert "x" in output
    assert "(x, y)ᵀ" in output
    assert "⎡x  y⎤" in output
