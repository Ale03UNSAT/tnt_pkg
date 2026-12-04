"""Tests for tntlib.Symbolic.expressions.

Run from the project root with:
    pytest -v tests/tests_symbolic/tests_expressions.py
"""

import numpy as np
import pytest
import sympy as sp

from tntlib.symbolic.expressions import (
    SymbolicObject,
    SymbolicExpression,
    SymbolicVector,
    SymbolicMatrix,
    SymbolicSet,
    SeriesResult,
    unwrap,
    _unwrap,
)

# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

@pytest.fixture
def symbols():
    x, y, z = sp.symbols("x y z", real=True)
    return x, y, z


# -----------------------------------------------------------------------------
# Wrapper utilities and base class
# -----------------------------------------------------------------------------

def test_unwrap_returns_underlying_sympy_object(symbols):
    x, _, _ = symbols
    expression = SymbolicExpression(x + 1)

    assert unwrap(expression) == x + 1
    assert _unwrap(expression) == x + 1
    assert unwrap(x) is x


def test_symbolic_object_is_abstract():
    with pytest.raises(TypeError):
        SymbolicObject(sp.Symbol("x"))


def test_copy_preserves_type_and_expression(symbols):
    x, _, _ = symbols
    original = SymbolicExpression(x + 1, name="f")
    copied = original.copy()

    assert isinstance(copied, SymbolicExpression)
    assert copied is not original
    assert copied.expr == original.expr
    assert copied.name == "f"


# -----------------------------------------------------------------------------
# SymbolicExpression
# -----------------------------------------------------------------------------

def test_scalar_construction_and_type_validation(symbols):
    x, _, _ = symbols
    expression = SymbolicExpression(x + 2)

    assert expression.expr == x + 2
    assert expression.symbols == {x}

    with pytest.raises(TypeError):
        SymbolicExpression(sp.eye(2))


def test_scalar_arithmetic(symbols):
    x, y, _ = symbols
    a = SymbolicExpression(x)
    b = SymbolicExpression(y)

    assert (a + b).expr == x + y
    assert (a - b).expr == x - y
    assert (a * b).expr == x * y
    assert (a / 2).expr == x / 2
    assert (2 / a).expr == 2 / x
    assert (a ** 2).expr == x**2
    assert (-a).expr == -x
    assert (2 + a).expr == x + 2
    assert (2 - a).expr == 2 - x


def test_scalar_times_vector_or_matrix_preserves_array_wrapper(symbols):
    x, _, _ = symbols
    scalar = SymbolicExpression(x)
    vector = SymbolicVector([1, 2])
    matrix = SymbolicMatrix([[1, 2], [3, 4]])

    vector_result = scalar * vector
    matrix_result = scalar * matrix

    assert isinstance(vector_result, SymbolicVector)
    assert vector_result.expr == sp.Matrix([x, 2*x])
    assert isinstance(matrix_result, SymbolicMatrix)
    assert matrix_result.expr == x * sp.Matrix([[1, 2], [3, 4]])


def test_substitution_accepts_wrapped_keys_and_values(symbols):
    x, y, _ = symbols
    expression = SymbolicExpression(x**2 + 1)

    result = expression.sub({SymbolicExpression(x): SymbolicExpression(y)})

    assert isinstance(result, SymbolicExpression)
    assert result.expr == y**2 + 1


def test_simplification_methods(symbols):
    x, _, _ = symbols
    expression = SymbolicExpression((x**2 - 1) / (x - 1))

    assert expression.simplify().expr == x + 1
    assert expression.simplify("factor").expr == sp.factor(expression.expr)
    assert expression.expand().expr == sp.expand(expression.expr)
    assert expression.factor().expr == sp.factor(expression.expr)

    with pytest.raises(ValueError):
        expression.simplify("unknown")


def test_series_expansion_at_zero_and_finite_point(symbols):
    x, _, _ = symbols
    expression = SymbolicExpression(sp.exp(x))

    result_zero = expression.series(x, point=0, order=5)
    assert isinstance(result_zero, SeriesResult)
    assert result_zero.expanded.expr == 1 + x + x**2/2 + x**3/6 + x**4/24
    assert result_zero.coefficients[0].expr == 1
    assert result_zero.coefficients[1].expr == 1
    assert result_zero.coefficients[2].expr == sp.Rational(1, 2)
    assert result_zero.variable == x
    assert result_zero.point == 0
    assert result_zero.order == 5

    result_one = expression.series(x, point=1, order=3)
    expected = sp.exp(1) * (1 + (x - 1) + (x - 1)**2 / 2)
    assert sp.simplify(result_one.expanded.expr - expected) == 0


def test_series_expansion_at_infinity(symbols):
    x, _, _ = symbols
    result = SymbolicExpression(1 / (1 + x)).series(x, point=sp.oo, order=4)

    assert isinstance(result, SeriesResult)
    assert sp.simplify(result.expanded.expr - (1/x - 1/x**2 + 1/x**3)) == 0
    assert result.coefficients[-1].expr == 1
    assert result.coefficients[-2].expr == -1


def test_series_rejects_invalid_arguments(symbols):
    x, y, _ = symbols
    expression = SymbolicExpression(sp.exp(x))

    with pytest.raises(TypeError):
        expression.series(x + y)
    with pytest.raises(ValueError):
        expression.series(x, order=0)
    with pytest.raises(ValueError):
        expression.series(x, order=2.5)


def test_scalar_numpy_conversion(symbols):
    x, _, _ = symbols
    function = SymbolicExpression(x**2 + 1).tonumpy()

    assert function(2.0) == pytest.approx(5.0)


# -----------------------------------------------------------------------------
# SymbolicVector
# -----------------------------------------------------------------------------

def test_vector_construction_normalizes_to_column(symbols):
    x, y, _ = symbols

    column = SymbolicVector([x, y])
    row = SymbolicVector(sp.Matrix([[x, y]]))

    assert column.shape == (2, 1)
    assert row.shape == (2, 1)
    assert row.expr == column.expr
    assert len(column) == 2
    assert column.size == 2


def test_vector_construction_rejects_invalid_inputs():
    with pytest.raises(TypeError):
        SymbolicVector(3)
    with pytest.raises(TypeError):
        SymbolicVector("abc")
    with pytest.raises(ValueError):
        SymbolicVector(sp.zeros(2, 2))
    with pytest.raises(ValueError):
        SymbolicVector([])


def test_vector_indexing_iteration_and_transpose(symbols):
    x, y, _ = symbols
    vector = SymbolicVector([x, y], name="v")

    assert vector[0].expr == x
    assert vector[1].expr == y
    assert vector[0, 0].expr == x
    assert [entry.expr for entry in vector] == [x, y]
    assert isinstance(vector.T, SymbolicMatrix)
    assert vector.T.shape == (1, 2)
    assert vector.H.shape == (1, 2)
    assert vector.T.name == "v"

    with pytest.raises(IndexError):
        _ = vector[0, 1]


def test_vector_arithmetic_and_dimension_checks(symbols):
    x, y, _ = symbols
    vector = SymbolicVector([x, y])
    other = SymbolicVector([1, 2])

    assert (vector + other).expr == sp.Matrix([x + 1, y + 2])
    assert (vector - other).expr == sp.Matrix([x - 1, y - 2])
    assert (2 * vector).expr == sp.Matrix([2*x, 2*y])
    assert (vector / 2).expr == sp.Matrix([x/2, y/2])
    assert (-vector).expr == sp.Matrix([-x, -y])

    with pytest.raises(TypeError):
        vector * other
    with pytest.raises(ValueError):
        vector.dot([1, 2, 3])


def test_vector_dot_inner_outer_and_norm(symbols):
    x, y, _ = symbols
    vector = SymbolicVector([x, y])
    other = SymbolicVector([1, 2])

    assert vector.dot(other).expr == x + 2*y
    assert vector.inner(other).expr == sp.conjugate(x) + 2*sp.conjugate(y)
    assert vector.outer(other).expr == sp.Matrix([[x, 2*x], [y, 2*y]])
    assert vector.norm().expr == sp.sqrt(sp.conjugate(x)*x + sp.conjugate(y)*y)


def test_vector_numpy_conversion(symbols):
    x, y, _ = symbols
    function = SymbolicVector([x, y]).tonumpy()
    result = function(1.0, 2.0)

    assert isinstance(result, np.ndarray)
    assert result.shape == (2,)
    np.testing.assert_allclose(result, np.array([1.0, 2.0]))


# -----------------------------------------------------------------------------
# SymbolicMatrix
# -----------------------------------------------------------------------------

def test_matrix_construction_and_basic_properties():
    matrix = SymbolicMatrix([[1, 2], [3, 4]], name="A")

    assert matrix.shape == (2, 2)
    assert matrix.T.expr == sp.Matrix([[1, 3], [2, 4]])
    assert matrix.H.expr == sp.Matrix([[1, 3], [2, 4]])
    assert matrix.det.expr == -2
    assert matrix.inv.expr == sp.Matrix([[-2, 1], [sp.Rational(3, 2), sp.Rational(-1, 2)]])
    assert matrix.trace.expr == 5
    assert matrix.element(0, 1).expr == 2


def test_matrix_diagonal_returns_symbolic_set():
    matrix = SymbolicMatrix([[1, 2], [3, 4]])
    diagonal = matrix.diagonal()

    assert isinstance(diagonal, SymbolicSet)
    assert diagonal[0].expr == 1
    assert diagonal[1].expr == 4


def test_matrix_numpy_conversion(symbols):
    x, y, _, = symbols
    function = SymbolicMatrix([[x, y], [y, x]]).tonumpy()
    result = function(1.0, 2.0)

    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, np.array([[1.0, 2.0], [2.0, 1.0]]))


# -----------------------------------------------------------------------------
# SymbolicSet
# -----------------------------------------------------------------------------

def test_symbolic_set_access_iteration_and_symbols(symbols):
    x, y, _ = symbols
    collection = SymbolicSet({"a": x + 1, "b": y**2}, name="parameters")

    assert len(collection) == 2
    assert list(collection) == ["a", "b"]
    assert collection["a"].expr == x + 1
    assert set(collection.keys()) == {"a", "b"}
    assert set(collection.symbols) == {x, y}
    assert collection.name == "parameters"


def test_symbolic_set_rejects_matrix_values():
    with pytest.raises(TypeError):
        SymbolicSet({"matrix": sp.eye(2)})


def test_symbolic_set_substitution_simplification_and_grouping(symbols):
    x, y, _ = symbols
    collection = SymbolicSet({"a": x**2 - 1, "b": x*y + x})

    substituted = collection.sub({x: y})
    assert substituted["a"].expr == y**2 - 1

    simplified = collection.simplify("factor")
    assert simplified["a"].expr == (x - 1)*(x + 1)

    grouped = collection.group_by(x)
    assert sp.expand(grouped["b"].expr - x*(y + 1)) == 0

    with pytest.raises(ValueError):
        collection.simplify("invalid")


def test_symbolic_set_numpy_and_latex_conversion(symbols):
    x, y, _ = symbols
    collection = SymbolicSet({"a": x + 1, "b": y**2})

    numerical = collection.tonumpy()
    assert numerical["a"](2.0) == pytest.approx(3.0)
    assert numerical["b"](3.0) == pytest.approx(9.0)
    latex = collection.tolatex()
    assert set(latex) == {"a", "b"}
    assert latex["a"]


def test_empty_symbolic_set_has_no_symbols():
    assert SymbolicSet({}).symbols == set()


# -----------------------------------------------------------------------------
# Display and LaTeX
# -----------------------------------------------------------------------------

def test_display_methods_return_self_and_print(capsys, symbols):
    x, _, _ = symbols
    expression = SymbolicExpression(x + 1, name="f")
    assert expression.display() is expression
    assert "f" in capsys.readouterr().out
    assert expression.display(use_latex=True) is expression
    assert "f" in capsys.readouterr().out
    assert expression.tolatex() == sp.latex(x + 1)

    collection = SymbolicSet({"a": x + 1}, name="S")
    assert collection.display() is collection
    assert "a" in capsys.readouterr().out

    series = expression.series(x, order=3)
    assert series.display() is series
    assert "SERIES EXPANSION" in capsys.readouterr().out

# Additional tests for the extended vector/matrix algebra API.

def test_vector_matrix_products_and_cross_product():
    x, y, z = sp.symbols("x y z", real=True)
    vector = SymbolicVector([x, y, z])
    other = SymbolicVector([1, 2, 3])
    matrix = SymbolicMatrix([[1, 2, 3], [0, 1, 4], [5, 6, 0]])

    assert (matrix @ vector).expr == matrix.expr * vector.expr
    assert (vector @ matrix).expr == (vector.expr.T * matrix.expr).T
    assert (vector @ other).expr == (vector.expr.T * other.expr)[0]
    assert vector.cross(other).expr == vector.expr.cross(other.expr)
    with pytest.raises(TypeError):
        vector * other
    with pytest.raises(ValueError):
        vector.cross(SymbolicVector([1, 2]))


def test_vector_normalization_and_transpose_display(capsys):
    x, y = sp.symbols("x y", positive=True)
    vector = SymbolicVector([x, y])
    normalized = vector.normalized()
    assert sp.simplify(normalized.norm().expr**2 - 1) == 0
    assert vector.normalize().expr == normalized.expr
    assert r"^{T}" in vector.tolatex()
    vector.display()
    assert "ᵀ" in capsys.readouterr().out


def test_matrix_algebra_indexing_and_linear_algebra():
    matrix = SymbolicMatrix([[1, 2], [3, 4]])
    other = SymbolicMatrix([[2, 0], [0, 2]])
    assert (matrix + other).expr == matrix.expr + other.expr
    assert (matrix - other).expr == matrix.expr - other.expr
    assert (matrix * other).expr == matrix.expr * other.expr
    assert (matrix @ other).expr == matrix.expr * other.expr
    assert (3 * matrix).expr == 3 * matrix.expr
    assert (matrix / 2).expr == matrix.expr / 2
    assert matrix[0, 1].expr == 2
    assert matrix.rank == 2
    assert matrix.nullspace() == []
    assert SymbolicMatrix([[1, 2], [2, 4]]).nullspace()
    with pytest.raises(ValueError):
        matrix + SymbolicMatrix([[1, 2, 3]])


def test_matrix_eigen_methods_are_explicit_placeholders():
    matrix = SymbolicMatrix([[1, 0], [0, 2]])
    for method in (matrix.eigenvals, matrix.eigenvects, matrix.diagonalize):
        with pytest.raises(NotImplementedError):
            method()


def test_symbolic_set_arithmetic():
    x, y = sp.symbols("x y")
    first = SymbolicSet({"a": x + 1, "b": y})
    second = SymbolicSet({"a": 2, "b": 3})
    assert (first + second).expr == {"a": x + 3, "b": y + 3}
    assert (first - 2).expr == {"a": x - 1, "b": y - 2}
    assert (2 * first).expr == {"a": 2*x + 2, "b": 2*y}
    assert (first / 2).expr == {"a": x/2 + sp.Rational(1, 2), "b": y/2}
    with pytest.raises(ValueError):
        first + SymbolicSet({"different": 1})


def test_fractional_series_powers_are_supported():
    x = sp.symbols("x", positive=True)
    result = SymbolicExpression(sp.sqrt(x) + x).series(x, point=0, order=3)
    assert sp.Rational(1, 2) in result.coefficients.keys()
    assert result.coefficients[sp.Rational(1, 2)].expr == 1
    assert result.coefficients[1].expr == 1

# -----------------------------------------------------------------------------
# collect() methods
# -----------------------------------------------------------------------------

def test_collect_inherited_by_symbolic_expression(symbols):
    x, y, _ = symbols
    expression = SymbolicExpression(x + y*x + x**2 + y*x**2)

    result = expression.collect(x)

    assert isinstance(result, SymbolicExpression)
    assert sp.expand(result.expr - (x**2*(y + 1) + x*(y + 1))) == 0


def test_collect_can_expand_before_collecting(symbols):
    x, _, _ = symbols
    expression = SymbolicExpression(x + 2*x*(x + 3))

    result = expression.collect(x, expand_first=True)

    assert result.expr == 2*x**2 + 7*x


def test_collect_accepts_wrapped_reference_symbol(symbols):
    x, _, _ = symbols
    expression = SymbolicExpression(x + 2*x**2)

    result = expression.collect(SymbolicExpression(x))

    assert result.expr == 2*x**2 + x


def test_vector_collects_each_entry_independently(symbols):
    x, y, z = symbols
    vector = SymbolicVector([
        x + 2*x*(x + y),
        3*x + z*x*(x + 1),
    ], name="v")

    result = vector.collect(x, expand_first=True)

    expected = sp.Matrix([
        2*x**2 + (1 + 2*y)*x,
        z*x**2 + (3 + z)*x,
    ])
    assert isinstance(result, SymbolicVector)
    assert result.shape == vector.shape
    assert result.expr == expected
    assert result.name == "v"
    # Collection must not mutate the original vector.
    assert vector.expr == sp.Matrix([x + 2*x*(x + y), 3*x + z*x*(x + 1)])


def test_matrix_collects_each_entry_independently(symbols):
    x, y, z = symbols
    matrix = SymbolicMatrix([
        [x + 2*x*(x + y), 1 + x*(x + z)],
        [3*x + z*x*(x + 1), y + x**2],
    ], name="M")

    result = matrix.collect(x, expand_first=True)

    expected = sp.Matrix([
        [2*x**2 + (1 + 2*y)*x, x**2 + x*z + 1],
        [z*x**2 + (3 + z)*x, x**2 + y],
    ])
    assert isinstance(result, SymbolicMatrix)
    assert result.shape == matrix.shape
    assert result.expr.shape == expected.shape
    assert all(
        sp.simplify(result.expr[i, j] - expected[i, j]) == 0
        for i in range(expected.rows)
        for j in range(expected.cols)
    )
    assert result.name == "M"
    # Collection must not mutate the original matrix.
    assert matrix.expr[0, 0] == x + 2*x*(x + y)


def test_symbolic_set_collects_each_expression(symbols):
    x, y, z = symbols
    collection = SymbolicSet({
        "first": x + 2*x*(x + y),
        "second": 3*x + z*x*(x + 1),
    }, name="S")

    result = collection.collect(x, expand_first=True)

    assert isinstance(result, SymbolicSet)
    assert result.name == "S"
    assert result["first"].expr == 2*x**2 + (1 + 2*y)*x
    assert result["second"].expr == z*x**2 + (3 + z)*x


def test_symbolic_set_group_by_remains_compatible(symbols):
    x, y, _ = symbols
    collection = SymbolicSet({"a": x + 2*x*(x + y)})

    grouped = collection.group_by(x)

    assert grouped["a"].expr == 2*x**2 + (1 + 2*y)*x
    assert grouped.expr == collection.collect(x, expand_first=True).expr


def test_collect_forwards_sympy_options(symbols):
    x, y, _ = symbols
    expression = SymbolicExpression(x*y + x + y + 1)

    # SymPy's exact=True option is forwarded by the wrapper.
    result = expression.collect(x, exact=True)

    assert result.expr == x*(y + 1) + y + 1

if __name__ == "__main__":
    raise SystemExit(pytest.main(["-v", __file__]))

# -----------------------------------------------------------------------------
# Additional coverage: metadata and SymbolicObject API
# -----------------------------------------------------------------------------

def test_symbolic_object_metadata_initialization_and_properties(symbols):
    x, y, z = symbols
    expression = SymbolicExpression(
        x + y + z,
        variables=[x],
        parameters=[y],
        name="f",
    )

    assert expression.variables == (x,)
    assert expression.parameters == (y,)
    assert expression.unclassified_symbols() == (z,)

    with pytest.raises(ValueError):
        SymbolicExpression(x + y, variables=[x], parameters=[x])
    with pytest.raises(ValueError):
        SymbolicExpression(x + y, variables=[z])
    with pytest.raises(TypeError):
        SymbolicExpression(x + y, variables="x")
    with pytest.raises(TypeError):
        SymbolicExpression(x + y, parameters=[1])


def test_symbolic_object_set_variable_and_parameter_groups(symbols):
    x, y, z = symbols
    expression = SymbolicExpression(x + y + z)

    assert expression.set_variables(x) is expression
    assert expression.variables == (x,)
    assert set(expression.parameters) == {y, z}

    expression.set_parameters([y])
    assert expression.parameters == (y,)
    assert expression.variables == (x,)
    assert expression.unclassified_symbols() == (z,)

    expression.set_symbol_groups(variables=[z], parameters=[x])
    assert expression.variables == (z,)
    assert expression.parameters == (x,)
    assert expression.unclassified_symbols() == (y,)

    with pytest.raises(ValueError):
        expression.set_symbol_groups(variables=[x], parameters=[x])
    with pytest.raises(ValueError):
        expression.set_variables(sp.Symbol("missing"))


def test_set_variables_without_classifying_remaining_symbols(symbols):
    x, y, z = symbols
    expression = SymbolicExpression(
        x + y + z,
        variables=[x],
        parameters=[y],
    )

    expression.set_variables([z], classify_remaining=False)
    assert expression.variables == (z,)
    assert expression.parameters == (y,)
    assert expression.unclassified_symbols() == (x,)


def test_symbolic_metadata_is_preserved_by_copy_operations(symbols):
    x, y = symbols[0], symbols[1]
    expression = SymbolicExpression(
        x + y,
        name="f",
        variables=[x],
        parameters=[y],
    )

    copied = expression.copy()
    expanded = expression.expand()
    substituted = expression.sub({y: 2})

    assert copied.variables == (x,)
    assert copied.parameters == (y,)
    assert copied.name == "f"
    assert expanded.variables == (x,)
    assert expanded.parameters == (y,)
    assert substituted.variables == (x,)
    assert substituted.parameters == ()
    assert substituted.unclassified_symbols() == ()


def test_sympy_conversion_protocol(symbols):
    x, _, _ = symbols
    expression = SymbolicExpression(x + 1)

    assert sp.sympify(expression) == x + 1


# -----------------------------------------------------------------------------
# Additional coverage: coefficients and collection
# -----------------------------------------------------------------------------

def test_coeffs_univariate_order_and_zero_coefficients(symbols):
    x, _, _ = symbols
    expression = SymbolicExpression(3*x**4 + 2*x**2 + 7)

    descending = expression.coeffs(x, order="descending")
    ascending = expression.coeffs(x, order="ascending")

    assert [item.expr for item in descending] == [3, 0, 2, 0, 7]
    assert [item.expr for item in ascending] == [7, 0, 2, 0, 3]


def test_coeffs_multivariate_and_default_symbol_selection(symbols):
    x, y, _ = symbols
    expression = SymbolicExpression(2*x**2*y + 3*x*y**2 + 5)

    coefficients = expression.coeffs(symbols=[x, y])
    assert [item.expr for item in coefficients] == [2, 3, 5]

    declared = SymbolicExpression(
        2*x**2 + 3*y + 1,
        variables=[x],
        parameters=[y],
    )
    assert [item.expr for item in declared.coeffs()] == [2, 0, 3*y + 1]


def test_coeffs_rejects_invalid_variables_and_orders(symbols):
    x, y, _ = symbols
    expression = SymbolicExpression(x**2 + 1)

    with pytest.raises(ValueError):
        expression.coeffs(x, symbols=[x])
    with pytest.raises(ValueError):
        expression.coeffs(sp.Symbol("missing"))
    with pytest.raises(TypeError):
        expression.coeffs("x")
    with pytest.raises(ValueError):
        expression.coeffs(x, order="sideways")
    with pytest.raises(ValueError):
        expression.coeffs(symbols=[x, x])
    with pytest.raises(TypeError):
        expression.coeffs(symbols=[x, 1])

    non_polynomial = SymbolicExpression(sp.sin(x))
    with pytest.raises(sp.PolynomialError):
        non_polynomial.coeffs(x)


def test_collect_return_coefficients_and_validation(symbols):
    x, y, _ = symbols
    expression = SymbolicExpression(3*x**3 + 2*x + y)

    result = expression.collect(x, return_coeffs=True)
    assert [item.expr for item in result] == [3, 0, 2, y]

    ascending = expression.collect(x, order="ascending", return_coeffs=True)
    assert [item.expr for item in ascending] == [y, 2, 0, 3]

    with pytest.raises(ValueError):
        expression.collect(x, symbols=[x], return_coeffs=True)
    with pytest.raises(ValueError):
        expression.collect(x, order=None, return_coeffs=True)


def test_collect_uses_declared_variables_by_default(symbols):
    x, y, _ = symbols
    expression = SymbolicExpression(
        x*y + x + y + 1,
        variables=[x],
        parameters=[y],
    )

    result = expression.collect()
    assert sp.expand(result.expr - (x*(y + 1) + y + 1)) == 0


def test_collect_order_none_and_invalid_symbol_selection(symbols):
    x, y, _ = symbols
    expression = SymbolicExpression(x*y + x + y + 1)

    result = expression.collect(symbols=[x], order=None)
    assert sp.expand(result.expr - (x*(y + 1) + y + 1)) == 0

    with pytest.raises(ValueError):
        expression.collect(x, symbols=[x])
    with pytest.raises(ValueError):
        expression.collect(sp.Symbol("missing"))


def test_collect_vector_and_matrix_reject_coefficient_return(symbols):
    x, _, _ = symbols
    with pytest.raises(TypeError):
        SymbolicVector([x, x**2]).collect(x, return_coeffs=True)
    with pytest.raises(TypeError):
        SymbolicMatrix([[x, x**2]]).collect(x, return_coeffs=True)


# -----------------------------------------------------------------------------
# Additional coverage: SymbolicExpression arithmetic and series
# -----------------------------------------------------------------------------

def test_expression_reverse_arithmetic_and_symbolic_power(symbols):
    x, y, _ = symbols
    expression = SymbolicExpression(x)

    assert (2 - expression).expr == 2 - x
    assert (2 / expression).expr == 2 / x
    assert (expression ** SymbolicExpression(y)).expr == x**y
    assert (expression + SymbolicExpression(y)).expr == x + y


def test_expression_substitution_multiple_variables_and_simultaneous(symbols):
    x, y, z = symbols
    expression = SymbolicExpression(x + y)

    result = expression.sub({x: y, y: z})
    assert result.expr == y + z

    simultaneous = expression.sub({x: y, y: z}, simultaneous=True)
    assert simultaneous.expr == y + z


def test_expression_scalar_conversion_with_explicit_variable_order(symbols):
    x, y, _ = symbols
    function = SymbolicExpression(x + 10*y).tonumpy(variables=[y, x])

    assert function(2.0, 3.0) == pytest.approx(23.0)


def test_series_result_stores_expansion_and_coefficients(symbols):
    x, _, _ = symbols
    result = SymbolicExpression(sp.exp(x)).series(x, point=0, order=4)

    assert isinstance(result.expanded, SymbolicExpression)
    assert isinstance(result.coefficients, SymbolicSet)
    assert result.expanded.expr == 1 + x + x**2/2 + x**3/6
    assert result.coefficients.expr == {
        0: sp.Integer(1),
        1: sp.Integer(1),
        2: sp.Rational(1, 2),
        3: sp.Rational(1, 6),
    }


def test_series_accepts_wrapped_variable_and_point(symbols):
    x, _, _ = symbols
    result = SymbolicExpression(sp.exp(x)).series(
        SymbolicExpression(x),
        point=SymbolicExpression(1),
        order=3,
    )

    assert result.variable == x
    assert result.point == 1
    assert sp.simplify(
        result.expanded.expr - sp.exp(1)*(1 + (x - 1) + (x - 1)**2/2)
    ) == 0


def test_series_rejects_non_symbol_variable_and_boolean_order(symbols):
    x, y, _ = symbols
    expression = SymbolicExpression(sp.exp(x))

    with pytest.raises(TypeError):
        expression.series(x + y)
    with pytest.raises(ValueError):
        expression.series(x, order=True)


# -----------------------------------------------------------------------------
# Additional coverage: SymbolicVector
# -----------------------------------------------------------------------------

def test_vector_accepts_numpy_and_row_array_inputs(symbols):
    x, y, _ = symbols
    from_array = SymbolicVector(np.array([x, y], dtype=object))
    from_row = SymbolicVector(sp.Matrix([[x, y]]))

    assert from_array.expr == sp.Matrix([x, y])
    assert from_row.expr == sp.Matrix([x, y])


def test_vector_negative_indexing_and_invalid_tuple_index(symbols):
    x, y, _ = symbols
    vector = SymbolicVector([x, y])

    assert vector[-1].expr == y
    assert vector[-2].expr == x
    assert vector[0, -1].expr == x

    with pytest.raises(IndexError):
        _ = vector[0, 1]
    with pytest.raises(IndexError):
        _ = vector[0, 0, 0]


def test_vector_reverse_arithmetic_and_matrix_product(symbols):
    x, y, _ = symbols
    vector = SymbolicVector([x, y])

    assert sp.Matrix([1, 2]) - vector.expr == sp.Matrix([1 - x, 2 - y])
    assert (vector * sp.Matrix([[1, 2], [3, 4]])).expr == sp.Matrix([
        [x + 3*y],
        [2*x + 4*y],
    ])

    with pytest.raises(ValueError):
        vector * sp.Matrix([[1, 2, 3]])
    with pytest.raises(TypeError):
        vector / sp.eye(2)


def test_vector_products_validate_dimensions_and_types(symbols):
    x, y, _ = symbols
    vector = SymbolicVector([x, y])

    with pytest.raises(ValueError):
        vector.inner([1, 2, 3])
    with pytest.raises(ValueError):
        vector.dot([1, 2, 3])
    with pytest.raises(TypeError):
        SymbolicVector([1, 2]) * SymbolicVector([3, 4])


def test_vector_normalization_does_not_mutate_original():
    vector = SymbolicVector([3, 4])
    normalized = vector.normalized()

    assert normalized.expr == sp.Matrix([sp.Rational(3, 5), sp.Rational(4, 5)])
    assert vector.expr == sp.Matrix([3, 4])


def test_vector_complex_inner_product_and_hermitian_transpose():
    z = sp.Symbol("z")
    vector = SymbolicVector([z, sp.I])
    other = SymbolicVector([1, 2])

    assert vector.inner(other).expr == sp.conjugate(z) + 2*sp.conjugate(sp.I)
    assert vector.H.expr == sp.Matrix([[sp.conjugate(z), -sp.I]])


def test_vector_tonumpy_respects_explicit_variable_order(symbols):
    x, y, _ = symbols
    function = SymbolicVector([x + y, x - y]).tonumpy(variables=[y, x])

    np.testing.assert_allclose(
        function(2.0, 5.0),
        np.array([7.0, 3.0], dtype=complex),
    )


# -----------------------------------------------------------------------------
# Additional coverage: SymbolicMatrix
# -----------------------------------------------------------------------------

def test_matrix_accepts_numpy_arrays_and_rectangular_shapes():
    matrix = SymbolicMatrix(np.array([[1, 2, 3], [4, 5, 6]]))

    assert matrix.shape == (2, 3)
    assert matrix.T.expr == sp.Matrix([[1, 4], [2, 5], [3, 6]])
    assert matrix.diagonal().expr == {0: sp.Integer(1), 1: sp.Integer(5)}


def test_matrix_assignment_accepts_wrapped_values(symbols):
    x, y, _ = symbols
    matrix = SymbolicMatrix([[1, 2], [3, 4]])

    matrix[0, 1] = SymbolicExpression(x + y)
    assert matrix.expr[0, 1] == x + y

    matrix[1, 0] = 9
    assert matrix[1, 0].expr == 9


def test_matrix_slicing_returns_wrapped_matrix_or_vector():
    matrix = SymbolicMatrix([[1, 2, 3], [4, 5, 6]])

    row = matrix[0, :]
    column = matrix[:, 0]

    assert isinstance(row, SymbolicMatrix)
    assert isinstance(column, SymbolicVector)
    assert row.shape == (1, 3)
    assert column.shape == (2, 1)


def test_matrix_rejects_determinant_inverse_and_trace_for_rectangular_matrix():
    matrix = SymbolicMatrix([[1, 2, 3], [4, 5, 6]])

    with pytest.raises(ValueError):
        _ = matrix.det
    with pytest.raises(ValueError):
        _ = matrix.inv
    with pytest.raises(ValueError):
        _ = matrix.trace


def test_matrix_symbolic_determinant_inverse_and_singular_case(symbols):
    x, y, _ = symbols
    matrix = SymbolicMatrix([[x, 0], [0, y]])

    assert matrix.det.expr == x*y
    assert matrix.inv.expr == sp.Matrix([[1/x, 0], [0, 1/y]])

    singular = SymbolicMatrix([[1, 2], [2, 4]])
    with pytest.raises(Exception):
        _ = singular.inv


def test_matrix_reverse_products_and_scalar_division(symbols):
    x, _, _ = symbols
    matrix = SymbolicMatrix([[x, 0], [0, x]])

    left = SymbolicMatrix.__rmatmul__(matrix, sp.Matrix([[1, 2], [3, 4]]))
    assert isinstance(left, SymbolicMatrix)
    assert left.expr == sp.Matrix([[x, 2*x], [3*x, 4*x]])

    divided = matrix / 2
    assert divided.expr == sp.Matrix([[x/2, 0], [0, x/2]])

    with pytest.raises(TypeError):
        matrix / sp.eye(2)


def test_matrix_complex_conjugate_transpose():
    z = sp.Symbol("z")
    matrix = SymbolicMatrix([[z, sp.I], [1, 2]])

    assert matrix.H.expr == sp.Matrix([
        [sp.conjugate(z), 1],
        [-sp.I, 2],
    ])


def test_matrix_nullspace_returns_symbolic_vectors():
    matrix = SymbolicMatrix([[1, 2], [2, 4]])
    nullspace = matrix.nullspace()

    assert len(nullspace) == 1
    assert isinstance(nullspace[0], SymbolicVector)
    assert matrix.expr * nullspace[0].expr == sp.zeros(2, 1)


def test_matrix_tonumpy_respects_explicit_variable_order(symbols):
    x, y, _ = symbols
    function = SymbolicMatrix([[x + y, x - y]]).tonumpy(variables=[y, x])

    np.testing.assert_allclose(
        function(2.0, 5.0),
        np.array([[7.0, 3.0]], dtype=complex),
    )


# -----------------------------------------------------------------------------
# Additional coverage: SymbolicSet
# -----------------------------------------------------------------------------

def test_symbolic_set_values_items_and_wrapped_access(symbols):
    x, y, _ = symbols
    collection = SymbolicSet({"first": x + 1, "second": y + 2})

    assert list(collection.keys()) == ["first", "second"]
    assert list(collection.values()) == [x + 1, y + 2]
    assert list(collection.items()) == [
        ("first", x + 1),
        ("second", y + 2),
    ]
    assert collection["first"].name == "first"


def test_symbolic_set_metadata_classification_and_validation(symbols):
    x, y, z = symbols
    collection = SymbolicSet(
        {"a": x + y + z},
        variables=[x],
        parameters=[y],
    )

    assert collection.variables == (x,)
    assert collection.parameters == (y,)
    assert collection.unclassified_symbols() == (z,)

    assert collection.set_variables(z) is collection
    assert collection.variables == (z,)
    assert set(collection.parameters) == {x, y}

    collection.set_parameters(x)
    assert collection.parameters == (x,)
    assert collection.variables == (z,)

    collection.set_symbol_groups(variables=[y], parameters=[z])
    assert collection.variables == (y,)
    assert collection.parameters == (z,)

    with pytest.raises(ValueError):
        collection.set_symbol_groups(variables=[x], parameters=[x])
    with pytest.raises(ValueError):
        SymbolicSet({"a": x}, variables=[y])


def test_symbolic_set_set_variables_without_classifying_remaining(symbols):
    x, y, z = symbols
    collection = SymbolicSet(
        {"a": x + y + z},
        variables=[x],
        parameters=[y],
    )

    collection.set_variables(z, classify_remaining=False)
    assert collection.variables == (z,)
    assert collection.parameters == (y,)
    assert collection.unclassified_symbols() == (x,)


def test_symbolic_set_arithmetic_reverse_operations(symbols):
    x, y, _ = symbols
    collection = SymbolicSet({"a": x, "b": y})

    assert (10 - collection).expr == {"a": 10 - x, "b": 10 - y}
    assert (collection + 1).expr == {"a": x + 1, "b": y + 1}
    assert (-collection).expr == {"a": -x, "b": -y}


def test_symbolic_set_substitution_accepts_wrapped_keys_and_values(symbols):
    x, y, _ = symbols
    collection = SymbolicSet({"a": x**2})

    result = collection.sub({
        SymbolicExpression(x): SymbolicExpression(y),
    })

    assert result["a"].expr == y**2


def test_symbolic_set_collect_return_coefficients(symbols):
    x, y, _ = symbols
    collection = SymbolicSet({
        "first": 2*x**2 + y*x + 1,
        "second": 3*x**2 + 4,
    })

    coefficients = collection.collect(x, return_coeffs=True)

    assert [item.expr for item in coefficients["first"]] == [2, y, 1]
    assert [item.expr for item in coefficients["second"]] == [3, 0, 4]

    with pytest.raises(ValueError):
        collection.collect(x, order=None, return_coeffs=True)


def test_symbolic_set_collect_rejects_conflicting_symbol_arguments(symbols):
    x, y, _ = symbols
    collection = SymbolicSet({"a": x + y})

    with pytest.raises(ValueError):
        collection.collect(x, symbols=[x])


def test_symbolic_set_metadata_is_preserved_after_operations(symbols):
    x, y, _ = symbols
    collection = SymbolicSet(
        {"a": x + y},
        name="S",
        variables=[x],
        parameters=[y],
    )

    result = collection.simplify()
    assert result.name == "S"
    assert result.variables == (x,)
    assert result.parameters == (y,)

    substituted = collection.sub({y: 2})
    assert substituted.variables == (x,)
    assert substituted.parameters == ()


def test_symbolic_set_numpy_conversion_with_explicit_variable_order(symbols):
    x, y, _ = symbols
    functions = SymbolicSet({
        "sum": x + y,
        "difference": x - y,
    }).tonumpy(variables=[y, x])

    assert functions["sum"](2.0, 5.0) == pytest.approx(7.0)
    assert functions["difference"](2.0, 5.0) == pytest.approx(3.0)


# -----------------------------------------------------------------------------
# Additional coverage: display and LaTeX edge cases
# -----------------------------------------------------------------------------

def test_vector_and_matrix_latex_and_display(capsys, symbols):
    x, y, _ = symbols
    vector = SymbolicVector([x, y])
    matrix = SymbolicMatrix([[x, y], [1, 2]])

    assert r"\left(" in vector.tolatex()
    assert r"\begin{matrix}" in matrix.tolatex()

    vector.display()
    assert "ᵀ" in capsys.readouterr().out

    matrix.display(use_latex=True)
    assert r"\begin{matrix}" in capsys.readouterr().out


def test_symbolic_set_latex_display_and_repr(capsys, symbols):
    x, _, _ = symbols
    collection = SymbolicSet({"a": x + 1}, name="S")

    assert "SymbolicSet" in repr(collection)
    assert collection.tolatex()["a"] == sp.latex(x + 1)

    collection.display(use_latex=True)
    output = capsys.readouterr().out
    assert "S" in output
    assert "a:" in output


# -----------------------------------------------------------------------------
# Additional coverage: helper validation and wrapper edge cases
# -----------------------------------------------------------------------------

def test_unwrap_preserves_non_wrapper_objects():
    matrix = sp.eye(2)
    assert unwrap(matrix) is matrix
    assert unwrap(3) == 3


def test_vector_rejects_nested_two_dimensional_input():
    with pytest.raises(ValueError):
        SymbolicVector([[1, 2], [3, 4]])


def test_symbolic_set_empty_collection_operations():
    collection = SymbolicSet({})
    assert len(collection) == 0
    assert collection.keys() == {}.keys()
    assert len(collection.values()) == 0
    assert len(collection.items()) == 0
    assert (collection + 1).expr == {}
    assert collection.simplify().expr == {}


def test_symbolic_matrix_preserves_metadata_in_new_results(symbols):
    x, y, _ = symbols
    matrix = SymbolicMatrix(
        [[x, y], [0, x]],
        name="M",
        variables=[x],
        parameters=[y],
    )

    result = matrix + SymbolicMatrix([[1, 0], [0, 1]])
    assert result.name == "M"
    assert result.variables == (x,)
    assert result.parameters == (y,)


def test_symbolic_vector_preserves_metadata_in_new_results(symbols):
    x, y, _ = symbols
    vector = SymbolicVector(
        [x, y],
        name="v",
        variables=[x],
        parameters=[y],
    )

    result = 2 * vector
    assert result.name == "v"
    assert result.variables == (x,)
    assert result.parameters == (y,)

