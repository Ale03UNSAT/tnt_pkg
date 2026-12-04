"""Comprehensive tests for propagator definitions and symmetry rewriting.

Run from the repository root:
    pytest -v tests/tests_symbolic/tests_propagator.py
"""

import pytest
import sympy as sp

from tntlib.symbolic.expressions import (
    SymbolicExpression,
    SymbolicVector,
    SymbolicMatrix,
)
from tntlib.symbolic.propagator import (
    Propagator,
    PropagatorSymmetry,
    PropagatorSimplifier,
)


# =============================================================================
# Construction and propagator kinds
# =============================================================================

def test_default_propagator_is_scalar():
    propagator = Propagator()

    assert propagator.name == "G"
    assert propagator.kind == "scalar"
    assert propagator.nargs == 2
    assert propagator.matrix is False
    assert propagator.vector is False
    assert propagator.expression is None


def test_explicit_scalar_kind():
    propagator = Propagator("G", kind="scalar")

    assert propagator.kind == "scalar"
    assert propagator.nargs == 2


def test_legacy_matrix_flag():
    propagator = Propagator("G", matrix=True)

    assert propagator.kind == "matrix"
    assert propagator.matrix is True
    assert propagator.nargs == 4


def test_legacy_vector_flag():
    propagator = Propagator("G", vector=True)

    assert propagator.kind == "vector"
    assert propagator.vector is True
    assert propagator.nargs == 3


def test_kind_inferred_from_scalar_expression():
    x = sp.Symbol("x")
    propagator = Propagator("G", expression=sp.sin(x))

    assert propagator.kind == "scalar"
    assert propagator.expression == sp.sin(x)


def test_kind_inferred_from_symbolic_vector():
    x, y = sp.symbols("x y")
    propagator = Propagator("G", expression=SymbolicVector([x, y]))

    assert propagator.kind == "vector"
    assert propagator.expression == sp.Matrix([x, y])


def test_kind_inferred_from_column_vector():
    x, y = sp.symbols("x y")
    propagator = Propagator("G", expression=sp.Matrix([x, y]))

    assert propagator.kind == "vector"


def test_kind_inferred_from_row_vector():
    x, y = sp.symbols("x y")
    propagator = Propagator("G", expression=sp.Matrix([[x, y]]))

    assert propagator.kind == "vector"


def test_kind_inferred_from_square_matrix():
    x = sp.symbols("x0:4")
    propagator = Propagator("G", expression=sp.Matrix(2, 2, x))

    assert propagator.kind == "matrix"
    assert propagator.expression.shape == (2, 2)


def test_kind_inferred_from_nested_list_matrix():
    propagator = Propagator("G", expression=[[1, 2], [3, 4]])

    assert propagator.kind == "matrix"
    assert propagator.expression == sp.Matrix([[1, 2], [3, 4]])


@pytest.mark.parametrize("name", ["", "not a name", "x-y", "1G", "class"])
def test_invalid_propagator_names_are_rejected(name):
    with pytest.raises(ValueError, match="valid non-empty identifier"):
        Propagator(name)


def test_non_string_propagator_name_is_rejected():
    with pytest.raises(TypeError, match="name must be a string"):
        Propagator(sp.Symbol("G"))


def test_invalid_kind_is_rejected():
    with pytest.raises(ValueError, match="kind must be one of"):
        Propagator("G", kind="tensor")


def test_matrix_and_vector_flags_cannot_both_be_true():
    with pytest.raises(ValueError, match="only one"):
        Propagator("G", matrix=True, vector=True)


def test_kind_cannot_be_combined_with_legacy_selector():
    with pytest.raises(ValueError, match="either kind"):
        Propagator("G", kind="scalar", matrix=True)


def test_selector_flags_must_be_boolean():
    with pytest.raises(TypeError, match="must be booleans"):
        Propagator("G", vector=1)


def test_explicit_kind_must_match_expression_type():
    with pytest.raises(TypeError, match="but expression is"):
        Propagator("G", kind="scalar", expression=sp.Matrix([1, 2]))


# =============================================================================
# Abstract calls and explicit analytical expressions
# =============================================================================

def test_scalar_call_uses_two_arguments():
    k, t = sp.symbols("k t")
    propagator = Propagator("G")

    assert propagator(k, t) == sp.Function("G")(k, t)


def test_vector_call_uses_three_arguments():
    a, k, t = sp.symbols("a k t")
    propagator = Propagator("G", kind="vector")

    assert propagator(a, k, t) == sp.Function("G")(a, k, t)


def test_matrix_call_uses_four_arguments():
    i, j, k, t = sp.symbols("i j k t")
    propagator = Propagator("G", kind="matrix")

    assert propagator(i, j, k, t) == sp.Function("G")(i, j, k, t)


@pytest.mark.parametrize(
    "propagator,args",
    [
        (Propagator("G"), (sp.Symbol("k"),)),
        (Propagator("V", kind="vector"), (sp.Symbol("k"), sp.Symbol("t"))),
        (Propagator("M", kind="matrix"), (sp.Symbol("i"), sp.Symbol("j"), sp.Symbol("k"))),
    ],
)
def test_call_rejects_wrong_number_of_arguments(propagator, args):
    with pytest.raises(ValueError, match="expects"):
        propagator(*args)


def test_call_unwraps_tnt_scalar_arguments():
    k, t = sp.symbols("k t")
    propagator = Propagator("G")

    result = propagator(SymbolicExpression(k), SymbolicExpression(t))

    assert result == sp.Function("G")(k, t)


def test_call_rejects_matrix_arguments():
    propagator = Propagator("G")
    with pytest.raises(TypeError, match="Expected a scalar"):
        propagator(sp.eye(2), sp.Symbol("t"))


def test_scalar_element_returns_symbolic_expression():
    x = sp.Symbol("x")
    propagator = Propagator("G", expression=sp.exp(-x))

    result = propagator.element()

    assert isinstance(result, SymbolicExpression)
    assert result.expr == sp.exp(-x)
    assert result.name == "G component"


def test_vector_element_returns_requested_component():
    x, y = sp.symbols("x y")
    propagator = Propagator("V", expression=[x, y])

    result = propagator.element(1)

    assert isinstance(result, SymbolicExpression)
    assert result.expr == y


def test_matrix_element_returns_requested_entry():
    x = sp.symbols("x0:4")
    propagator = Propagator("M", expression=sp.Matrix(2, 2, x))

    result = propagator.element(1, 0)

    assert isinstance(result, SymbolicExpression)
    assert result.expr == x[2]


def test_element_requires_explicit_expression():
    propagator = Propagator("G")
    with pytest.raises(ValueError, match="no explicit expression"):
        propagator.element()


def test_element_checks_scalar_indices():
    propagator = Propagator("G", expression=sp.Symbol("x"))
    with pytest.raises(ValueError, match="takes no indices"):
        propagator.element(0)


def test_element_checks_vector_index_count():
    propagator = Propagator("V", expression=[1, 2])
    with pytest.raises(ValueError, match="requires element"):
        propagator.element()


def test_element_checks_matrix_index_count():
    propagator = Propagator("M", expression=sp.eye(2))
    with pytest.raises(ValueError, match="requires element"):
        propagator.element(0)


def test_set_expression_replaces_expression_and_returns_self():
    x, y = sp.symbols("x y")
    propagator = Propagator("G", expression=x)

    returned = propagator.set_expression(y)

    assert returned is propagator
    assert propagator.expression == y


def test_set_expression_rejects_incompatible_kind():
    propagator = Propagator("G", kind="scalar")
    with pytest.raises(TypeError):
        propagator.set_expression(sp.Matrix([1, 2]))


def test_matrix_expression_must_be_square():
    with pytest.raises(ValueError, match="must be square"):
        Propagator("M", kind="matrix", expression=sp.ones(2, 3))


def test_empty_matrix_expression_is_rejected():
    with pytest.raises(ValueError, match="cannot be empty"):
        Propagator("M", kind="matrix", expression=sp.zeros(0, 0))


# =============================================================================
# PropagatorSymmetry pattern matching
# =============================================================================

def test_symmetry_constructor_checks_argument_lengths():
    with pytest.raises(ValueError, match="same length"):
        PropagatorSymmetry("bad", (sp.Symbol("x"),), ())


def test_symmetry_constructor_checks_name():
    with pytest.raises(ValueError, match="non-empty"):
        PropagatorSymmetry("", (sp.Symbol("x"),), (sp.Symbol("x"),))


def test_symmetry_constructor_checks_canonical_type():
    with pytest.raises(TypeError, match="canonical must be a boolean"):
        PropagatorSymmetry("bad", (sp.Symbol("x"),), (sp.Symbol("x"),),
                           canonical=1)


def test_custom_symmetry_reorders_arguments():
    i, j, k, t = sp.symbols("i j k t")
    symmetry = PropagatorSymmetry(
        "exchange",
        (i, j, k, t),
        (j, i, k, t),
    )
    G = sp.Function("G")

    result = symmetry.apply(G(0, 1, 2, 3))

    assert result == G(1, 0, 2, 3)


def test_custom_symmetry_applies_multiplicative_factor():
    k, t = sp.symbols("k t")
    symmetry = PropagatorSymmetry(
        "odd_time",
        (k, -t),
        (k, t),
        factor=-1,
    )
    G = sp.Function("G")

    assert symmetry.apply(G(2, -3)) == -G(2, 3)


def test_custom_symmetry_repeated_pattern_symbol_must_match():
    x = sp.Symbol("x")
    symmetry = PropagatorSymmetry("diagonal", (x, x), (x, x))
    G = sp.Function("G")

    assert symmetry.apply(G(2, 2)) == G(2, 2)
    assert symmetry.apply(G(2, 3)) is None


def test_custom_symmetry_matches_nested_pattern_expressions():
    x, t = sp.symbols("x t")
    symmetry = PropagatorSymmetry(
        "negative_argument",
        (-x, t),
        (x, t),
    )
    G = sp.Function("G")

    assert symmetry.apply(G(-sp.Symbol("q"), 4)) == G(sp.Symbol("q"), 4)


def test_custom_symmetry_non_matching_function_arity_returns_none():
    x = sp.Symbol("x")
    symmetry = PropagatorSymmetry("identity", (x, x), (x, x))
    G = sp.Function("G")

    assert symmetry.apply(G(1)) is None


def test_canonical_symmetry_only_rewrites_one_order():
    i, j = sp.symbols("i j")
    symmetry = PropagatorSymmetry(
        "swap",
        (i, j),
        (j, i),
        canonical=True,
    )
    G = sp.Function("G")

    low, high = sorted((sp.Integer(1), sp.Integer(2)), key=sp.default_sort_key)

    assert symmetry.apply(G(high, low)) == G(low, high)
    assert symmetry.apply(G(low, high)) is None


# =============================================================================
# Built-in symmetry registration
# =============================================================================

def test_add_symmetry_checks_type_and_arity():
    propagator = Propagator("G")
    x = sp.Symbol("x")

    with pytest.raises(TypeError, match="PropagatorSymmetry"):
        propagator.add_symmetry("not a symmetry")

    wrong_arity = PropagatorSymmetry("wrong", (x,), (x,))
    with pytest.raises(ValueError, match="argument count"):
        propagator.add_symmetry(wrong_arity)


@pytest.mark.parametrize("sign", [0, 2, -2, sp.I])
def test_builtin_symmetries_reject_non_unit_sign(sign):
    k, t = sp.symbols("k t")
    propagator = Propagator("G", momentum=k, time=t)

    with pytest.raises(ValueError, match="sign must be"):
        propagator.add_momentum_parity(sign)


def test_momentum_parity_requires_momentum_metadata():
    propagator = Propagator("G")
    with pytest.raises(ValueError, match="Set momentum"):
        propagator.add_momentum_parity()


def test_time_parity_requires_time_metadata():
    propagator = Propagator("G")
    with pytest.raises(ValueError, match="Set time"):
        propagator.add_time_parity()


def test_scalar_momentum_parity_even():
    k, t = sp.symbols("k t")
    G = Propagator("G", momentum=k, time=t)
    G.add_momentum_parity(sign=1)

    simplified = PropagatorSimplifier(G).simplify(G(-k, t))

    assert simplified == G(k, t)


def test_scalar_momentum_parity_odd():
    k, t = sp.symbols("k t")
    G = Propagator("G", momentum=k, time=t)
    G.add_momentum_parity(sign=-1)

    simplified = PropagatorSimplifier(G).simplify(G(-k, t))

    assert simplified == -G(k, t)


def test_vector_momentum_parity():
    a, k, t = sp.symbols("a k t")
    G = Propagator("G", kind="vector", momentum=k)
    G.add_momentum_parity(-1)

    assert PropagatorSimplifier(G).simplify(G(a, -k, t)) == -G(a, k, t)


def test_matrix_momentum_parity():
    i, j, k, t = sp.symbols("i j k t")
    G = Propagator("G", kind="matrix", momentum=k)
    G.add_momentum_parity(1)

    assert PropagatorSimplifier(G).simplify(G(i, j, -k, t)) == G(i, j, k, t)


def test_scalar_time_parity():
    k, t = sp.symbols("k t")
    G = Propagator("G", time=t)
    G.add_time_parity(-1)

    assert PropagatorSimplifier(G).simplify(G(k, -t)) == -G(k, t)


def test_vector_time_parity():
    a, k, t = sp.symbols("a k t")
    G = Propagator("G", kind="vector", time=t)
    G.add_time_parity(1)

    assert PropagatorSimplifier(G).simplify(G(a, k, -t)) == G(a, k, t)


def test_matrix_time_parity():
    i, j, k, t = sp.symbols("i j k t")
    G = Propagator("G", kind="matrix", time=t)
    G.add_time_parity(-1)

    assert PropagatorSimplifier(G).simplify(G(i, j, k, -t)) == -G(i, j, k, t)


def test_time_index_exchange():
    i, j, k, t = sp.symbols("i j k t")
    G = Propagator("G", kind="matrix", time=t)
    G.add_time_index_exchange(-1)

    result = PropagatorSimplifier(G).simplify(G(i, j, k, -t))

    assert result == -G(j, i, k, t)


def test_transpose_symmetry_canonical_order():
    i, j, k, t = sp.symbols("i j k t")
    G = Propagator("G", kind="matrix")
    G.add_transpose_symmetry(1)
    simplifier = PropagatorSimplifier(G)

    # SymPy's default sort order places integer 0 before integer 1.
    assert simplifier.simplify(G(1, 0, k, t)) == G(0, 1, k, t)
    assert simplifier.simplify(G(0, 1, k, t)) == G(0, 1, k, t)


def test_add_default_symmetries_registers_only_selected_rules():
    k, t = sp.symbols("k t")
    G = Propagator("G", momentum=k, time=t)
    returned = G.add_default_symmetries(momentum_parity=-1, time_parity=1)

    assert returned is G
    assert [sym.name for sym in G.symmetries] == [
        "momentum_parity",
        "time_parity",
    ]


def test_add_default_symmetries_rejects_inapplicable_matrix_rule():
    G = Propagator("G")
    with pytest.raises(ValueError, match="Set momentum"):
        G.add_default_symmetries(momentum_parity=1)


def test_clear_symmetries_removes_all_rules():
    k = sp.Symbol("k")
    G = Propagator("G", momentum=k)
    G.add_momentum_parity()

    returned = G.clear_symmetries()

    assert returned is G
    assert G.symmetries == []


# =============================================================================
# PropagatorSimplifier and wrapper preservation
# =============================================================================

def test_simplifier_accepts_single_propagator():
    G = Propagator("G")
    simplifier = PropagatorSimplifier(G)

    assert simplifier.propagators == [G]


def test_simplifier_accepts_multiple_propagators():
    G = Propagator("G")
    H = Propagator("H")
    simplifier = PropagatorSimplifier([G, H])

    assert simplifier.propagators == [G, H]


def test_simplifier_rejects_non_propagator():
    with pytest.raises(TypeError, match="Propagator instance"):
        PropagatorSimplifier([object()])


def test_duplicate_registration_of_same_object_is_idempotent():
    G = Propagator("G")
    simplifier = PropagatorSimplifier()
    simplifier.add_propagator(G).add_propagator(G)

    assert simplifier.propagators == [G]


def test_duplicate_function_name_with_different_rules_is_rejected():
    G1 = Propagator("G")
    G2 = Propagator("G")
    simplifier = PropagatorSimplifier(G1)

    with pytest.raises(ValueError, match="already registered"):
        simplifier.add_propagator(G2)


def test_simplifier_combines_multiple_symmetry_factors():
    k, t = sp.symbols("k t")
    G = Propagator("G", momentum=k, time=t)
    G.add_momentum_parity(-1)
    G.add_time_parity(-1)

    result = PropagatorSimplifier(G).simplify(G(-k, -t))

    assert result == G(k, t)


def test_simplifier_rewrites_all_matching_calls_in_expression():
    k, t = sp.symbols("k t")
    G = Propagator("G", momentum=k)
    G.add_momentum_parity(-1)
    H = Propagator("H")
    simplifier = PropagatorSimplifier([G, H])

    expression = G(-k, t) + 2 * G(k, t) + H(k, t)
    expected = -G(k, t) + 2 * G(k, t) + H(k, t)

    assert simplifier.simplify(expression) == expected


def test_simplifier_rewrites_nested_calls():
    k, t = sp.symbols("k t")
    G = Propagator("G", momentum=k)
    G.add_momentum_parity(1)
    H = Propagator("H")
    simplifier = PropagatorSimplifier([G, H])

    expression = H(G(-k, t), t)

    assert simplifier.simplify(expression) == H(G(k, t), t)


def test_simplify_propagators_performs_one_pass():
    k, t = sp.symbols("k t")
    G = Propagator("G", momentum=k)
    G.add_momentum_parity(-1)
    simplifier = PropagatorSimplifier(G)

    assert simplifier.simplify_propagators(G(-k, t)) == -G(k, t)


def test_simplify_preserves_symbolic_expression_wrapper():
    k, t = sp.symbols("k t")
    G = Propagator("G", momentum=k)
    G.add_momentum_parity(1)
    wrapped = SymbolicExpression(G(-k, t), name="test expression")

    result = PropagatorSimplifier(G).simplify(wrapped)

    assert isinstance(result, SymbolicExpression)
    assert result.name == "test expression"
    assert result.expr == G(k, t)


def test_simplify_preserves_symbolic_vector_wrapper():
    k, t = sp.symbols("k t")
    G = Propagator("G", momentum=k)
    G.add_momentum_parity(1)
    wrapped = SymbolicVector([G(-k, t), G(k, t)], name="vector")

    result = PropagatorSimplifier(G).simplify(wrapped)

    assert isinstance(result, SymbolicVector)
    assert result.name == "vector"
    assert result.expr == sp.Matrix([G(k, t), G(k, t)])


def test_simplify_preserves_symbolic_matrix_wrapper():
    k, t = sp.symbols("k t")
    G = Propagator("G", momentum=k)
    G.add_momentum_parity(1)
    wrapped = SymbolicMatrix([[G(-k, t), 0], [0, G(k, t)]], name="matrix")

    result = PropagatorSimplifier(G).simplify(wrapped)

    assert isinstance(result, SymbolicMatrix)
    assert result.name == "matrix"
    assert result.expr == sp.Matrix([[G(k, t), 0], [0, G(k, t)]])


@pytest.mark.parametrize("max_passes", [0, -1, 1.5, True, "2"])
def test_simplify_rejects_invalid_max_passes(max_passes):
    with pytest.raises(ValueError, match="max_passes"):
        PropagatorSimplifier().simplify(sp.Symbol("x"), max_passes=max_passes)


def test_simplify_rejects_non_boolean_algebraic_flag():
    with pytest.raises(TypeError, match="algebraic"):
        PropagatorSimplifier().simplify(sp.Symbol("x"), algebraic=1)


def test_algebraic_simplification_is_optional():
    x = sp.Symbol("x")
    simplifier = PropagatorSimplifier()

    result = simplifier.simplify((x**2 - 1) / (x - 1), algebraic=True)

    assert result == x + 1


def test_display_returns_propagator(capsys):
    G = Propagator("G")
    returned = G.display()
    output = capsys.readouterr().out

    assert returned is G
    assert "Propagator: G" in output
    assert "Type: scalar" in output
    assert "Registered symmetries:" in output


def test_repr_includes_kind_and_symmetry_count():
    G = Propagator("G")
    assert "kind='scalar'" in repr(G)
    assert "symmetries=0" in repr(G)


def test_symmetry_repr_is_informative():
    x = sp.Symbol("x")
    symmetry = PropagatorSymmetry("identity", (x,), (x,))
    assert "name='identity'" in repr(symmetry)
    assert "canonical=False" in repr(symmetry)
