"""Comprehensive tests for the geometry-aware Propagator API.

Run:
    pytest -v tests/tests_symbolic/tests_propagator.py
"""
import pytest
import sympy as sp

from tntlib.symbolic.propagator import Propagator, PropagatorSymmetry, PropagatorSimplifier
from tntlib.symbolic.expressions import (
    SymbolicExpression, SymbolicScalar, SymbolicVector, SymbolicMatrix
)


# Construction, geometry, and metadata

def test_default_propagator_is_scalar_with_unspecified_arguments():
    G = Propagator()
    assert G.name == "G"
    assert G.kind == "scalar"
    assert G.nargs is None
    assert G.shape is None
    assert G.expr is None
    assert not hasattr(G, "expression")


def test_legacy_geometry_selectors_are_supported():
    assert Propagator("V", vector=True, dimension=2).kind == "vector"
    assert Propagator("M", matrix=True, shape=(2, 3)).kind == "matrix"


@pytest.mark.parametrize("name", ["", "not a name", "x-y", "1G", "class"])
def test_invalid_names_are_rejected(name):
    with pytest.raises(ValueError, match="valid non-empty identifier"):
        Propagator(name)


def test_non_string_name_is_rejected():
    with pytest.raises(TypeError, match="name must be a string"):
        Propagator(sp.Symbol("G"))


def test_invalid_kind_is_rejected():
    with pytest.raises(ValueError, match="kind must be one of"):
        Propagator("G", kind="tensor")


def test_kind_and_legacy_selector_cannot_be_combined():
    with pytest.raises(ValueError, match="either kind"):
        Propagator("G", kind="scalar", matrix=True)


def test_matrix_and_vector_selectors_are_mutually_exclusive():
    with pytest.raises(ValueError, match="only one"):
        Propagator("G", matrix=True, vector=True)


def test_geometry_selectors_must_be_boolean():
    with pytest.raises(TypeError, match="must be booleans"):
        Propagator("G", vector=1)


@pytest.mark.parametrize("dimension", [0, -1, 1.5, True, "2"])
def test_invalid_vector_dimensions_are_rejected(dimension):
    with pytest.raises(ValueError, match="positive integer"):
        Propagator("V", kind="vector", dimension=dimension)


@pytest.mark.parametrize("shape", [(0, 2), (2, 0), (1,), (2, 2, 2), (2.5, 2), (True, 2)])
def test_invalid_matrix_shapes_are_rejected(shape):
    with pytest.raises(ValueError, match="shape must contain"):
        Propagator("M", kind="matrix", shape=shape)


def test_vector_requires_dimension_or_expression():
    with pytest.raises(ValueError, match="requires dimension"):
        Propagator("V", kind="vector")


def test_matrix_requires_shape_dimension_or_expression():
    with pytest.raises(ValueError, match="requires shape"):
        Propagator("M", kind="matrix")


def test_matrix_dimension_is_square_shorthand():
    assert Propagator("M", kind="matrix", dimension=3).shape == (3, 3)


def test_matrix_rows_cols_are_shape_shorthand():
    assert Propagator("M", kind="matrix", rows=2, cols=4).shape == (2, 4)


def test_rows_and_cols_must_be_supplied_together():
    with pytest.raises(ValueError, match="both rows and cols"):
        Propagator("M", kind="matrix", rows=2)


def test_shape_and_rows_cols_are_mutually_exclusive():
    with pytest.raises(ValueError, match="shape or rows/cols"):
        Propagator("M", kind="matrix", shape=(2, 2), rows=2, cols=2)


def test_rectangular_matrix_geometry_is_supported():
    assert Propagator("M", kind="matrix", shape=(2, 3)).shape == (2, 3)


def test_scalar_geometry_rejects_dimension_or_shape():
    with pytest.raises(ValueError, match="Scalar propagators"):
        Propagator("G", dimension=2)


def test_vector_geometry_rejects_shape():
    with pytest.raises(ValueError, match="use dimension"):
        Propagator("V", kind="vector", dimension=2, shape=(2, 1))


def test_kind_is_inferred_from_expression_geometry():
    x, y = sp.symbols("x y")
    assert Propagator("g", expression=x + y).kind == "scalar"
    assert Propagator("v", expression=sp.Matrix([x, y])).kind == "vector"
    assert Propagator("m", expression=sp.eye(2)).kind == "matrix"


def test_explicit_kind_must_match_expression_geometry():
    with pytest.raises(TypeError, match="conflicts"):
        Propagator("G", kind="scalar", expression=sp.Matrix([1, 2]))


def test_vector_dimension_is_inferred_and_validated_from_expression():
    x, y = sp.symbols("x y")
    assert Propagator("V", expression=[x, y]).shape == (2, 1)
    with pytest.raises(ValueError, match="dimension does not match"):
        Propagator("V", kind="vector", dimension=3, expression=[x, y])


def test_matrix_shape_is_inferred_and_validated_from_expression():
    M = Propagator("M", expression=sp.ones(2, 3))
    assert M.shape == (2, 3)
    with pytest.raises(ValueError, match="shape does not match"):
        Propagator("M", kind="matrix", shape=(3, 2), expression=sp.ones(2, 3))


# Independent variables and evaluation

def test_variables_define_nargs_and_validate_call_arity():
    k, omega = sp.symbols("k omega")
    G = Propagator("G", variables=(k, omega))
    assert G.nargs == 2
    assert isinstance(G(k, omega), SymbolicScalar)
    assert G(k, omega).expr == sp.Function("G")(k, omega)
    with pytest.raises(TypeError, match="expects 2"):
        G(k)


def test_single_symbol_variables_are_normalized_to_tuple():
    k = sp.Symbol("k")
    G = Propagator("G", variables=k)
    assert G.variables == (k,)
    assert G.nargs == 1


def test_abstract_propagator_without_variables_accepts_arbitrary_arguments():
    k, t, q = sp.symbols("k t q")
    assert Propagator("G")(k, t, q).expr == sp.Function("G")(k, t, q)


def test_momentum_time_and_frequency_infer_variable_order():
    k, t, omega = sp.symbols("k t omega")
    G = Propagator("G", momentum=k, time=t)
    F = Propagator("F", momentum=k, frequency=omega)
    assert G.variables == (k, t)
    assert F.variables == (k, omega)


def test_time_and_frequency_cannot_both_be_supplied():
    k, t, omega = sp.symbols("k t omega")
    with pytest.raises(ValueError, match="time or frequency"):
        Propagator("G", momentum=k, time=t, frequency=omega)


def test_call_unwraps_symbolic_arguments_and_infers_metadata():
    k, t = sp.symbols("k t")
    value = Propagator("G")(SymbolicExpression(k), SymbolicExpression(t))
    assert isinstance(value, SymbolicScalar)
    assert value.expr == sp.Function("G")(k, t)
    assert set(value.variables) == {k, t}


def test_call_rejects_matrix_argument():
    with pytest.raises(TypeError, match="scalar"):
        Propagator("G")(sp.eye(2))


def test_explicit_scalar_expression_is_substituted():
    k, t = sp.symbols("k t")
    G = Propagator("G", expression=sp.exp(-k*t), variables=(k, t))
    assert G(2, 3).expr == sp.exp(-6)


def test_explicit_expression_requires_variables_for_nonempty_call():
    G = Propagator("G", expression=sp.Symbol("a"))
    with pytest.raises(ValueError, match="variables"):
        G(1)


def test_explicit_expression_can_be_evaluated_without_arguments():
    a = sp.Symbol("a")
    assert Propagator("G", expression=a)().expr == a


def test_vector_call_returns_symbolic_vector():
    k = sp.Symbol("k")
    V = Propagator("V", kind="vector", dimension=2, variables=(k,))
    result = V(k)
    assert isinstance(result, SymbolicVector)
    assert result.shape == (2, 1)
    assert result.expr == sp.Matrix([sp.Function("V")(0, k), sp.Function("V")(1, k)])


def test_matrix_call_returns_symbolic_matrix():
    k = sp.Symbol("k")
    M = Propagator("M", kind="matrix", shape=(2, 3), variables=(k,))
    result = M(k)
    assert isinstance(result, SymbolicMatrix)
    assert result.shape == (2, 3)
    assert result.expr[1, 2] == sp.Function("M")(1, 2, k)


def test_explicit_vector_expression_is_evaluated_componentwise():
    k = sp.Symbol("k")
    V = Propagator("V", expression=[k, k**2], variables=(k,))
    assert V(3).expr == sp.Matrix([3, 9])


def test_explicit_matrix_expression_is_evaluated_componentwise():
    k = sp.Symbol("k")
    M = Propagator("M", expression=[[k, 1], [0, k**2]], variables=(k,))
    assert M(4).expr == sp.Matrix([[4, 1], [0, 16]])


# Component access

def test_vector_component_handle_and_element_alias():
    k = sp.Symbol("k")
    V = Propagator("V", kind="vector", dimension=2, variables=(k,))
    assert V[1](k).expr == sp.Function("V")(1, k)
    assert V.element(1)(k).expr == V[1](k).expr


def test_matrix_component_handle_and_element_alias():
    k = sp.Symbol("k")
    M = Propagator("M", kind="matrix", shape=(2, 3), variables=(k,))
    assert M[1, 2](k).expr == sp.Function("M")(1, 2, k)
    assert M.element(1, 2)(k).expr == M[1, 2](k).expr


def test_explicit_component_handle_evaluates_selected_entry():
    k = sp.Symbol("k")
    V = Propagator("V", expression=[k, k + 1], variables=(k,))
    assert V[1](5).expr == 6


def test_scalar_element_returns_propagator_callable():
    G = Propagator("G", expression=sp.Symbol("a"))
    assert G.element() is G


@pytest.mark.parametrize("index", [-1, 2])
def test_vector_component_bounds_are_checked(index):
    V = Propagator("V", kind="vector", dimension=2)
    with pytest.raises(IndexError, match="outside"):
        V[index](sp.Symbol("k"))


def test_matrix_component_bounds_are_checked_per_axis():
    M = Propagator("M", kind="matrix", shape=(2, 3))
    with pytest.raises(IndexError):
        M[2, 0](sp.Symbol("k"))
    with pytest.raises(IndexError):
        M[0, 3](sp.Symbol("k"))


def test_boolean_component_index_is_rejected():
    V = Propagator("V", kind="vector", dimension=2)
    with pytest.raises(TypeError, match="Boolean"):
        V[True](sp.Symbol("k"))


def test_noninteger_component_index_is_rejected():
    V = Propagator("V", kind="vector", dimension=2)
    with pytest.raises(TypeError, match="integers"):
        V[sp.Rational(1, 2)](sp.Symbol("k"))


def test_scalar_propagator_cannot_be_indexed():
    with pytest.raises(TypeError, match="cannot be indexed"):
        _ = Propagator("G")[0]


def test_matrix_indexing_requires_two_indices():
    with pytest.raises(IndexError, match="two indices"):
        _ = Propagator("M", kind="matrix", shape=(2, 2))[0]


# Explicit expression mutation

def test_set_expression_replaces_expression_and_returns_self():
    x, y = sp.symbols("x y")
    G = Propagator("G", expression=x)
    assert G.set_expression(y) is G
    assert G.expr == y


def test_propagator_uses_expr_as_its_expression_attribute():
    x = sp.Symbol("x")
    G = Propagator("G", expression=x)
    assert G.expr == x
    assert not hasattr(G, "expression")


def test_set_expression_can_update_variable_order():
    x, y = sp.symbols("x y")
    G = Propagator("G", expression=x)
    G.set_expression(x*y, variables=(x, y))
    assert G.variables == (x, y)
    assert G(x, y).expr == x*y


def test_set_expression_rejects_geometry_mismatch():
    with pytest.raises(TypeError, match="geometry"):
        Propagator("G").set_expression(sp.Matrix([1, 2]))


# PropagatorSymmetry matching

def test_symmetry_constructor_validates_name_arity_and_canonical():
    x = sp.Symbol("x")
    with pytest.raises(ValueError, match="non-empty"):
        PropagatorSymmetry("", (x,), (x,))
    with pytest.raises(ValueError, match="equal lengths"):
        PropagatorSymmetry("bad", (x,), ())
    with pytest.raises(TypeError, match="canonical"):
        PropagatorSymmetry("bad", (x,), (x,), canonical=1)


def test_symmetry_enforces_repeated_pattern_symbol_consistency():
    x = sp.Symbol("x")
    rule = PropagatorSymmetry("diagonal", (x, x), (x, x))
    G = sp.Function("G")
    assert rule.apply(G(2, 2)) == G(2, 2)
    assert rule.apply(G(2, 3)) is None


def test_symmetry_reorders_arguments():
    i, j = sp.symbols("i j")
    rule = PropagatorSymmetry("swap", (i, j), (j, i))
    assert rule.apply(sp.Function("G")(0, 1)) == sp.Function("G")(1, 0)


def test_symmetry_applies_factor():
    k = sp.Symbol("k")
    rule = PropagatorSymmetry("odd", (-k,), (k,), factor=-1)
    assert rule.apply(sp.Function("G")(-2)) == -sp.Function("G")(2)


def test_signed_pattern_matches_zero_mode():
    k = sp.Symbol("k")
    rule = PropagatorSymmetry("odd", (-k,), (k,), factor=-1)
    assert rule.apply(sp.Function("G")(0)) == -sp.Function("G")(0)


def test_canonical_rule_rewrites_only_one_orientation():
    i, j = sp.symbols("i j")
    rule = PropagatorSymmetry("swap", (i, j), (j, i), canonical=True)
    G = sp.Function("G")
    assert rule.apply(G(2, 1)) == G(1, 2)
    assert rule.apply(G(1, 2)) is None


# Symmetry registration and helper methods

def test_add_symmetry_accepts_object_or_patterns():
    x = sp.Symbol("x")
    G = Propagator("G")
    symmetry = PropagatorSymmetry("identity", (x,), (x,))
    assert G.add_symmetry(symmetry) is symmetry
    H = Propagator("H")
    assert isinstance(H.add_symmetry(name="identity", target_args=(x,), source_args=(x,)), PropagatorSymmetry)


def test_add_symmetry_checks_type_and_declared_arity():
    k, t = sp.symbols("k t")
    G = Propagator("G", variables=(k, t))
    with pytest.raises(TypeError, match="PropagatorSymmetry"):
        G.add_symmetry("bad")
    rule = PropagatorSymmetry("wrong", (k,), (k,))
    with pytest.raises(ValueError, match="requires 2 total"):
        G.add_symmetry(rule)


@pytest.mark.parametrize("sign", [0, 2, -2, sp.I])
def test_parity_helpers_reject_invalid_signs(sign):
    k, t = sp.symbols("k t")
    G = Propagator("G", momentum=k, time=t)
    with pytest.raises(ValueError, match="sign must"):
        G.add_momentum_parity(sign)


def test_parity_helpers_require_variable_metadata():
    G = Propagator("G")
    with pytest.raises(ValueError, match="variables"):
        G.add_variable_parity(0)
    with pytest.raises(ValueError, match="momentum"):
        G.add_momentum_parity()


def test_variable_parity_accepts_symbol_or_position():
    k, t = sp.symbols("k t")
    G = Propagator("G", variables=(k, t))
    G.add_variable_parity(k, -1)
    G.add_variable_parity(1, 1)
    assert PropagatorSimplifier(G).simplify(G(-k, -t)).expr == (-G(k, t)).expr


def test_variable_parity_rejects_unknown_symbol_and_invalid_position():
    k, t, q = sp.symbols("k t q")
    G = Propagator("G", variables=(k, t))
    with pytest.raises(ValueError, match="declared"):
        G.add_variable_parity(q)
    with pytest.raises(IndexError, match="position"):
        G.add_variable_parity(2)


def test_momentum_time_and_frequency_parity():
    k, t, omega = sp.symbols("k t omega")
    G = Propagator("G", momentum=k, time=t)
    G.add_momentum_parity(-1)
    G.add_time_parity(1)
    assert PropagatorSimplifier(G).simplify(G(-k, -t)).expr == (-G(k, t)).expr
    F = Propagator("F", momentum=k, frequency=omega)
    F.add_frequency_parity(-1)
    assert PropagatorSimplifier(F).simplify(F(k, -omega)).expr == (-F(k, omega)).expr


def test_matrix_index_exchange_is_canonical():
    k = sp.Symbol("k")
    M = Propagator("M", kind="matrix", shape=(2, 2), variables=(k,))
    M.add_index_exchange(-1)
    simplify = PropagatorSimplifier(M).simplify
    assert simplify(M[1, 0](k)).expr == (-M[0, 1](k)).expr
    assert simplify(M[0, 1](k)).expr == M[0, 1](k).expr


def test_momentum_index_exchange():
    k, t = sp.symbols("k t")
    M = Propagator("M", kind="matrix", shape=(2, 2), momentum=k, time=t)
    M.add_momentum_index_exchange(-1)
    assert PropagatorSimplifier(M).simplify(M[1, 0](-k, t)).expr == (-M[0, 1](k, t)).expr


def test_time_index_exchange():
    k, t = sp.symbols("k t")
    M = Propagator("M", kind="matrix", shape=(2, 2), momentum=k, time=t)
    M.add_time_index_exchange(1)
    assert PropagatorSimplifier(M).simplify(M[0, 1](k, -t)).expr == M[1, 0](k, t).expr


def test_default_symmetries_register_selected_rules():
    k, t = sp.symbols("k t")
    M = Propagator("M", kind="matrix", shape=(2, 2), momentum=k, time=t)
    assert M.add_default_symmetries(
        momentum_parity=-1, index_exchange=1, time_index_exchange=-1
    ) is M
    assert [rule.name for rule in M.symmetries] == [
        "parity_0", "index_exchange", "time_index_exchange"
    ]


def test_clear_symmetries_returns_self():
    k = sp.Symbol("k")
    G = Propagator("G", variables=(k,))
    G.add_variable_parity(0)
    assert G.clear_symmetries() is G
    assert G.symmetries == []


# Simplifier behavior and wrapper preservation

def test_simplifier_registration_and_duplicate_protection():
    G, H = Propagator("G"), Propagator("H")
    simplifier = PropagatorSimplifier(G)
    assert simplifier.add_propagator(H) is simplifier
    assert simplifier.propagators == [G, H]
    assert simplifier.add_propagator(G) is simplifier
    with pytest.raises(ValueError, match="already registered"):
        simplifier.add_propagator(Propagator("G"))


def test_simplifier_rejects_non_propagator():
    with pytest.raises(TypeError, match="Propagator"):
        PropagatorSimplifier([object()])


def test_simplifier_rewrites_multiple_and_nested_calls():
    k, t = sp.symbols("k t")
    G = Propagator("G", momentum=k, time=t)
    G.add_momentum_parity(-1)
    H = Propagator("H")
    expression = G(-k, t) + 2*G(k, t) + H(G(-k, t), t)
    expected = -G(k, t) + 2*G(k, t) + H(-G(k, t), t)
    assert PropagatorSimplifier([G, H]).simplify(expression).expr == expected.expr


def test_simplify_propagators_performs_one_pass():
    k, t = sp.symbols("k t")
    G = Propagator("G", momentum=k, time=t)
    G.add_momentum_parity(-1)
    assert PropagatorSimplifier(G).simplify_propagators(G(-k, t)).expr == (-G(k, t)).expr


@pytest.mark.parametrize("wrapper", [SymbolicExpression, SymbolicScalar, SymbolicVector, SymbolicMatrix])
def test_simplifier_preserves_wrapper_type_and_metadata(wrapper):
    k, t, a = sp.symbols("k t a")
    G = Propagator("G", momentum=k, time=t)
    G.add_momentum_parity(1)
    if wrapper is SymbolicVector:
        wrapped = wrapper([G(-k, t), a], name="wrapped", variables=[a], parameters=[t])
    elif wrapper is SymbolicMatrix:
        wrapped = wrapper([[G(-k, t), a], [0, 1]], name="wrapped", variables=[a], parameters=[t])
    else:
        wrapped = wrapper(G(-k, t) + a, name="wrapped", variables=[a], parameters=[t])
    result = PropagatorSimplifier(G).simplify(wrapped)
    assert isinstance(result, wrapper)
    assert result.name == "wrapped"
    assert result.variables == (a,)
    assert result.parameters == (t,)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2"])
def test_simplifier_rejects_invalid_max_passes(bad):
    with pytest.raises(ValueError, match="max_passes"):
        PropagatorSimplifier().simplify(sp.Symbol("x"), max_passes=bad)


def test_simplifier_requires_boolean_algebraic_flag():
    with pytest.raises(TypeError, match="algebraic"):
        PropagatorSimplifier().simplify(sp.Symbol("x"), algebraic=1)


def test_algebraic_simplification_is_opt_in():
    x = sp.Symbol("x")
    expression = (x**2 - 1)/(x - 1)
    simplifier = PropagatorSimplifier()
    assert simplifier.simplify(expression) == expression
    assert simplifier.simplify(expression, algebraic=True) == x + 1


def test_odd_symmetry_annihilates_zero_mode():
    k = sp.Symbol("k")
    G = Propagator("G", variables=(k,))
    G.add_variable_parity(0, -1)
    assert PropagatorSimplifier(G).simplify(G(0)).expr == 0


def test_display_and_repr(capsys):
    G = Propagator("G", variables=(sp.Symbol("k"),))
    assert G.display() is G
    output = capsys.readouterr().out
    assert "Propagator: G" in output
    assert "Geometry: scalar" in output
    assert "Variables:" in output
    assert "kind='scalar'" in repr(G)
