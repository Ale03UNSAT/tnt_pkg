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



# ---------------------------------------------------------------------------
# Additional coverage: constructors, rebinding, metadata propagation,
# geometry-changing operations, error paths, and collection behaviour.
# ---------------------------------------------------------------------------

def test_unwrap_recurses_through_nested_containers(xyz):
    x, y, _ = xyz
    scalar = SymbolicExpression(x + 1)
    vector = SymbolicVector([x, y])
    matrix = SymbolicMatrix([[x, y]])
    nested = {
        "items": [scalar, (vector, matrix)],
        "plain": sp.Integer(3),
    }

    result = unwrap(nested)
    assert result["items"][0] == x + 1
    assert result["items"][1][0] == sp.Matrix([x, y])
    assert result["items"][1][1] == sp.Matrix([[x, y]])
    assert result["plain"] == 3


def test_scalar_constructor_rejects_matrix_and_invalid_symbol_groups(xyz):
    x, y, _ = xyz
    with pytest.raises(TypeError):
        SymbolicExpression(sp.Matrix([[x]]))
    with pytest.raises(TypeError):
        SymbolicExpression(x, parameters=[1])
    with pytest.raises(TypeError):
        SymbolicExpression(x, variables="x")


def test_scalar_parameter_mutator_and_classification(xyz):
    x, y, z = xyz
    expression = SymbolicExpression(x + y + z, variables=[x], parameters=[y])

    assert expression.set_parameters([z]) is expression
    assert expression.variables == (x,)
    assert expression.parameters == (z,)
    assert expression.unclassified_symbols() == (y,)

    expression.set_variables([y], classify_remaining=True)
    assert expression.variables == (y,)
    assert expression.parameters == (x, z)


def test_scalar_substitution_updates_metadata_categories(xyz):
    x, y, z = xyz
    expression = SymbolicExpression(
        x + y, variables=[x], parameters=[y]
    )

    replaced = expression.sub({x: z + 1, y: 4})
    assert replaced.expr == z + 5
    assert replaced.variables == (z,)
    assert replaced.parameters == ()
    assert expression.expr == x + y  # substitution is non-mutating

    parameter_replaced = expression.sub({y: z})
    assert parameter_replaced.variables == (x,)
    assert parameter_replaced.parameters == (z,)


def test_scalar_arithmetic_with_matrix_returns_matrix_wrapper(xyz):
    x, y, _ = xyz
    scalar = SymbolicExpression(x, variables=[x])
    matrix = sp.Matrix([[1, 2], [3, 4]])

    result = scalar * matrix
    assert isinstance(result, SymbolicMatrix)
    assert result.expr == x * matrix
    assert result.variables == (x,)


def test_scalar_collect_options_and_multiple_generators(xyz):
    x, y, z = xyz
    expression = SymbolicExpression(2*x**2*y + 3*x*y**2 + z)

    coefficients = expression.coeffs(symbols=[x, y])
    assert [item.expr for item in coefficients] == [2, 3, z]

    collected = expression.collect(symbols=[x, y], order=None)
    assert sp.expand(collected.expr - expression.expr) == 0

    with pytest.raises(ValueError):
        expression.collect(variable=x, symbols=[y])
    with pytest.raises(ValueError):
        expression.collect(return_coeffs=True, order=None)
    with pytest.raises(ValueError):
        expression.coeffs(symbols=[x, x])


def test_scalar_series_coefficients_about_shifted_point(xyz):
    x, _, _ = xyz
    result = SymbolicExpression(x**2).series(x, point=2, order=3)

    assert sp.expand(result.expanded.expr - (4 + 4*(x-2) + (x-2)**2)) == 0
    assert {
        power: coefficient.expr
        for power, coefficient in result.coefficients.expr.items()
    } == {0: 4, 1: 4, 2: 1}


def test_field_call_rebinds_composite_arguments_and_checks_arity(xyz):
    x, y, z = xyz
    field = SymbolicScalar(sp.Function("f")(x, y), variables=[x, y])

    evaluated = field(z, x + y)
    assert evaluated.expr == sp.Function("f")(z, x + y)
    assert evaluated.variables == (z, x, y)
    assert evaluated.name == field.name
    with pytest.raises(TypeError):
        field(x)


def test_field_substitution_is_exact_non_mutating_and_updates_metadata(xyz):
    x, y, z = xyz
    field = SymbolicScalar(sp.Function("f")(x, y), variables=[x, y],
                           parameters=[z])

    result = field.sub({x: z + 1})
    assert result.expr == sp.Function("f")(z + 1, y)
    assert result.variables == (z, y)
    assert result.parameters == ()
    assert field.expr == sp.Function("f")(x, y)


def test_field_with_variables_rebinds_undefined_functions(xyz):
    x, y, z = xyz
    f = sp.Function("f")
    g = sp.Function("g")
    field = SymbolicScalar(f(x, y) + g(x, y), variables=[x, y])

    rebound = field.with_variables(z, x)
    assert rebound.expr == f(z, x) + g(z, x)
    assert rebound.variables == (z, x)
    with pytest.raises(TypeError):
        field.with_variables("z", x)
    with pytest.raises(ValueError):
        field.with_variables(z)


def test_generated_scalar_vector_and_matrix_fields(xyz):
    x, y, _ = xyz

    scalar = SymbolicScalar("f", x, y)
    vector = SymbolicVector("A", x, y, dim=3)
    matrix = SymbolicMatrix("M", x, y, rows=2, cols=3)

    assert scalar.expr == sp.Function("f")(x, y)
    assert vector.shape == (3, 1)
    assert vector.variables == (x, y)
    assert vector[2].expr == sp.Function("A_2")(x, y)
    assert matrix.shape == (2, 3)
    assert matrix[1, 2].expr == sp.Function("M_12")(x, y)


def test_generated_fields_from_entries_rebind_function_arguments(xyz):
    x, y, z = xyz
    f = sp.Function("f")
    vector = SymbolicVector("A", z, entries=[f(x)])
    matrix = SymbolicMatrix("M", z, rows=1, cols=2,
                            entries=[[f(x), f(x, x)]])

    assert vector[0].expr == f(z)
    assert matrix[0, 0].expr == f(z)
    # Calls with an arity different from the new independent-variable count
    # are deliberately left untouched.
    assert matrix[0, 1].expr == f(x, x)


def test_scalar_field_arithmetic_merges_metadata(xyz):
    x, y, z = xyz
    f = SymbolicScalar(sp.Function("f")(x), variables=[x], parameters=[z])
    g = SymbolicScalar(sp.Function("g")(y), variables=[y])

    result = f + g
    assert result.variables == (x, y)
    assert result.parameters == (z,)
    assert result.expr == sp.Function("f")(x) + sp.Function("g")(y)


def test_vector_geometry_component_access_and_invalid_inputs(xyz):
    x, y, z = xyz
    with pytest.raises(TypeError):
        SymbolicVector(x)
    with pytest.raises(ValueError):
        SymbolicVector([[x, y], [y, z]])
    with pytest.raises(ValueError):
        SymbolicVector([])

    vector = SymbolicVector([x, y, z], variables=[x, y])
    assert vector.size == 3
    assert len(vector) == 3
    assert len(vector.entries) == 3
    assert vector.component(1).expr == y
    with pytest.raises(IndexError):
        _ = vector[0, 1]


def test_vector_outer_and_cross_products(xyz):
    x, y, z = xyz
    a = SymbolicVector([x, y, z])
    b = SymbolicVector([1, 2, 3])

    assert a.outer(b).expr == sp.Matrix([
        [x, 2*x, 3*x],
        [y, 2*y, 3*y],
        [z, 2*z, 3*z],
    ])
    assert a.cross(b).expr == sp.Matrix([
        3*y - 2*z, z - 3*x, 2*x - y
    ])
    with pytest.raises(ValueError):
        SymbolicVector([x, y]).cross([1, 2])
    with pytest.raises(ValueError):
        a.cross([1, 2])


def test_vector_dot_inner_norm_and_normalization(xyz):
    x, y, _ = xyz
    a = SymbolicVector([x, y])
    b = SymbolicVector([1, 2])

    assert a.dot(b).expr == x + 2*y
    assert a.inner(b).expr == x + 2*y
    assert a.norm().expr == sp.sqrt(x**2 + y**2)
    normalized = a.normalized()
    assert sp.simplify(normalized[0].expr - x/sp.sqrt(x**2 + y**2)) == 0
    assert sp.simplify(normalized[1].expr - y/sp.sqrt(x**2 + y**2)) == 0


def test_vector_arithmetic_rejects_incompatible_geometry(xyz):
    x, y, z = xyz
    vector = SymbolicVector([x, y])
    with pytest.raises(ValueError):
        vector + SymbolicVector([z])
    with pytest.raises(TypeError):
        vector - [x, y, z]
    with pytest.raises(TypeError):
        vector * SymbolicVector([1, 2])


def test_matrix_constructor_and_geometry_validation(xyz):
    x, y, z = xyz
    with pytest.raises(TypeError):
        SymbolicMatrix("M")
    with pytest.raises(ValueError):
        SymbolicMatrix([[x, y], [z]])
    matrix = SymbolicMatrix([[x, y, z]])
    assert matrix.shape == (1, 3)
    assert matrix.entries[0][1].expr == y


def test_matrix_generated_entries_and_shape_validation(xyz):
    x, y, _ = xyz
    with pytest.raises(ValueError):
        SymbolicMatrix("M", rows=2, cols=2, entries=[[x]])
    with pytest.raises(TypeError):
        SymbolicMatrix("M", variables=[x])

    generated = SymbolicMatrix("M", x, rows=2, cols=2)
    assert generated.shape == (2, 2)
    assert generated[1, 0].expr == sp.Function("M_10")(x)


def test_matrix_products_preserve_geometry_and_metadata(xyz):
    x, y, z = xyz
    left = SymbolicMatrix([[x, 0], [0, x]], variables=[x], parameters=[z])
    right = SymbolicMatrix([[1, y], [y, 1]], variables=[y])

    product = left @ right
    assert isinstance(product, SymbolicMatrix)
    assert product.expr == sp.Matrix([[x, x*y], [x*y, x]])
    assert product.variables == (x, y)
    assert product.parameters == (z,)

    vector = SymbolicVector([1, 2], variables=[y])
    vector_result = left * vector
    assert isinstance(vector_result, SymbolicVector)
    assert vector_result.expr == sp.Matrix([x, 2*x])
    assert vector_result.variables == (x, y)


def test_matrix_rectangular_operations_and_error_paths(xyz):
    x, y, z = xyz
    rectangular = SymbolicMatrix([[x, y, z], [1, 2, 3]])
    assert rectangular.rank == 2
    assert rectangular[:, 1].shape == (2, 1)
    assert rectangular[0, :].shape == (1, 3)
    with pytest.raises(ValueError):
        _ = rectangular.det
    with pytest.raises(ValueError):
        _ = rectangular.inv
    with pytest.raises(ValueError):
        _ = rectangular.trace
    with pytest.raises(ValueError):
        rectangular * sp.eye(2)


def test_matrix_assignment_nullspace_and_diagonal(xyz):
    x, y, _ = xyz
    matrix = SymbolicMatrix([[x, 0], [0, y]])
    matrix[0, 1] = 2
    assert matrix.expr[0, 1] == 2
    assert matrix.diagonal()[0].expr == x
    assert matrix.diagonal()[1].expr == y

    nullspace = SymbolicMatrix([[1, 1], [2, 2]]).nullspace()
    assert len(nullspace) == 1
    assert isinstance(nullspace[0], SymbolicVector)
    assert sp.Matrix([[1, 1], [2, 2]]) * nullspace[0].expr == sp.zeros(2, 1)


def test_matrix_decomposition_methods_are_explicitly_unimplemented(xyz):
    x, _, _ = xyz
    matrix = SymbolicMatrix([[x, 0], [0, 1]])
    with pytest.raises(NotImplementedError):
        matrix.eigenvals()
    with pytest.raises(NotImplementedError):
        matrix.eigenvects()
    with pytest.raises(NotImplementedError):
        matrix.diagonalize()


def test_symbolic_set_constructor_infers_metadata_and_wraps_geometry(xyz):
    x, y, z = xyz
    f = SymbolicScalar(sp.Function("f")(x), variables=[x], parameters=[z])
    vector = sp.Matrix([x, y])
    collection = SymbolicSet({"field": f, "vector": vector, "scalar": y**2})

    assert collection.variables == (x,)
    assert collection.parameters == (z,)
    assert isinstance(collection["vector"], SymbolicVector)
    assert isinstance(collection["scalar"], SymbolicExpression)
    assert collection.symbols == {x, y}


def test_symbolic_set_binary_operations_and_key_validation(xyz):
    x, y, z = xyz
    first = SymbolicSet({"a": x, "b": y})
    second = SymbolicSet({"a": 1, "b": z})

    added = first + second
    assert added["a"].expr == x + 1
    assert added["b"].expr == y + z
    assert list(added) == ["a", "b"]

    scaled = 2 * first
    assert scaled["a"].expr == 2*x
    assert (first - 1)["b"].expr == y - 1
    assert (first / 2)["a"].expr == x/2
    assert (-first)["b"].expr == -y

    with pytest.raises(ValueError):
        first + SymbolicSet({"a": 1, "c": 2})


def test_symbolic_set_substitution_and_rebinding(xyz):
    x, y, z = xyz
    f = sp.Function("f")
    collection = SymbolicSet({
        "f": SymbolicScalar(f(x), variables=[x]),
        "g": SymbolicExpression(x + y, variables=[x], parameters=[y]),
    })

    substituted = collection.sub({x: z})
    assert substituted["f"].expr == f(z)
    assert substituted["g"].expr == z + y
    assert substituted.variables == (z,)
    assert substituted.parameters == (y,)

    rebound = collection.with_variables(z)
    assert rebound["f"].expr == f(z)
    assert rebound["g"].expr == x + y  # plain expressions are not function fields


def test_symbolic_set_collect_and_collection_order(xyz):
    x, y, z = xyz
    collection = SymbolicSet({
        "poly": 2*x**2 + 3*x + 1,
        "independent": x + y + z,
    })

    collected = collection.collect(variable=x, expand_first=True)
    assert sp.expand(collected["poly"].expr - (2*x**2 + 3*x + 1)) == 0
    assert collected["independent"].expr == x + y + z

    with pytest.raises(ValueError):
        SymbolicSet({"poly": x**2, "independent": y + z}).collect(variable=x)

    coefficients = collection.collect(variable=x, return_coeffs=True)
    assert [item.expr for item in coefficients["poly"]] == [2, 3, 1]


def test_symbolic_set_numpy_conversion_and_latex(xyz):
    x, y, _ = xyz
    collection = SymbolicSet({"f": x + y, "g": x*y})
    functions = collection.tonumpy(variables=[x, y])

    assert functions["f"](2, 3) == 5
    assert functions["g"](2, 3) == 6
    assert set(collection.tolatex()) == {"f", "g"}


def test_series_result_display_returns_self(capsys, xyz):
    x, _, _ = xyz
    result = SymbolicExpression(sp.exp(x)).series(x, order=3)
    assert result.display() is result
    output = capsys.readouterr().out
    assert "SERIES EXPANSION" in output
    assert "COEFFICIENTS" in output



@pytest.mark.parametrize("operation", ("dot", "inner", "outer", "cross"))
def test_vector_products_merge_both_operands_metadata(xyz, operation):
    x, y, z = xyz
    p, q = sp.symbols("p q", real=True)
    left = SymbolicVector([x, 1, 0], variables=[x], parameters=[p])
    right = SymbolicVector([1, y, z], variables=[y, z], parameters=[q])

    result = getattr(left, operation)(right)

    assert result.variables == (x, y, z)
    assert result.parameters == (p, q)
