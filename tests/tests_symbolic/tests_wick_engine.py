"""Comprehensive tests for the NoiseField-based Gaussian Wick engine.

Run:
    pytest -v tests/tests_symbolic/tests_wick_engine.py
"""
import pytest
import sympy as sp

from tntlib.symbolic.expressions import (
    SymbolicExpression, SymbolicScalar, SymbolicVector, SymbolicMatrix
)
from tntlib.symbolic.noise_field import NoiseField
from tntlib.symbolic.noise_covariance import NoiseCovariance
from tntlib.symbolic.wick_engine import WickEngine


def _expr(value):
    """Return the raw SymPy expression from a TNT scalar wrapper."""
    return value.expr if isinstance(value, SymbolicScalar) else value


# Engine construction and field registration

def test_engine_registers_primary_noise_field():
    xi = NoiseField("xi")
    engine = WickEngine(noise=xi)
    assert engine.field == xi.function
    assert engine.fields[xi.function] is xi


def test_legacy_generic_field_remains_available():
    engine = WickEngine(field_name="Psi")
    k, t = sp.symbols("k t")
    assert engine.field_at(k, t) == sp.Function("Psi")(k, t)


def test_field_at_returns_wrapped_primary_noise_value():
    t = sp.Symbol("t")
    xi = NoiseField("xi")
    value = WickEngine(noise=xi).field_at(t)
    assert isinstance(value, SymbolicScalar)
    assert value.expr == sp.Function("xi")(t)


def test_registering_multiple_noise_fields():
    xi, eta = NoiseField("xi"), NoiseField("eta")
    engine = WickEngine(noise=xi)
    assert engine.register_noise(eta) is engine
    assert engine.fields[xi.function] is xi
    assert engine.fields[eta.function] is eta


def test_registration_rejects_non_noise_field():
    with pytest.raises(TypeError, match="NoiseField"):
        WickEngine().register_noise(object())


def test_same_name_different_noise_field_identity_is_rejected():
    xi = NoiseField("xi")
    engine = WickEngine(noise=xi)
    other = NoiseField("xi")
    with pytest.raises(ValueError):
        engine.register_noise(other)


def test_registering_noise_clears_moment_cache():
    xi, eta = NoiseField("xi"), NoiseField("eta")
    engine = WickEngine(noise=xi)
    engine._cache[(sp.Integer(1),)] = sp.Integer(1)
    engine.register_noise(eta)
    assert engine._cache == {}


def test_legacy_field_placeholder_can_be_replaced_by_noise_field():
    engine = WickEngine(field_name="xi")
    xi = NoiseField("xi")
    assert engine.register_noise(xi) is engine
    assert engine.field_at(1).expr == sp.Function("xi")(1)


# Explicit covariance registration

def test_add_contraction_requires_registered_fields():
    xi = NoiseField("xi")
    engine = WickEngine(noise=xi)
    t = sp.Symbol("t")
    with pytest.raises(ValueError, match="registered"):
        engine.add_contraction(sp.Function("other")(t), xi(t), 1)


def test_add_contraction_rejects_matrix_covariance():
    xi = NoiseField("xi")
    engine = WickEngine(noise=xi)
    t = sp.Symbol("t")
    with pytest.raises(TypeError, match="scalar"):
        engine.add_contraction(xi(t), xi(t), sp.eye(2))


def test_contraction_pairs_are_unordered_for_classical_fields():
    xi, eta = NoiseField("xi"), NoiseField("eta")
    engine = WickEngine(noise=xi).register_noise(eta)
    t = sp.Symbol("t")
    engine.add_contraction(xi(t), eta(t), 3)
    assert engine.contraction(eta(t), xi(t)) == 3


def test_missing_contraction_raises_key_error():
    xi = NoiseField("xi")
    engine = WickEngine(noise=xi)
    t, s = sp.symbols("t s")
    with pytest.raises(KeyError, match="No contraction registered"):
        engine.contraction(xi(t), xi(s))


def test_scalar_covariance_helper_registers_variance():
    xi = NoiseField("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    assert engine.add_covariance(xi, sp.Symbol("sigma2"), t) is engine
    assert _expr(engine.average(xi(t)**2)) == sp.Symbol("sigma2")


def test_scalar_covariance_helper_accepts_args_keyword():
    xi = NoiseField("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, 7, args=(t,))
    assert _expr(engine.average(xi(t)**2)) == 7


def test_covariance_argument_styles_cannot_be_mixed():
    xi = NoiseField("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    with pytest.raises(TypeError, match="positionally or with args"):
        engine.add_covariance(xi, 1, t, args=(t,))


def test_vector_covariance_matrix_registers_all_component_pairs():
    xi = NoiseField("xi", vector=True, dimension=2)
    D = NoiseCovariance([[2, 3], [3, 5]], noise=xi)
    engine = WickEngine(noise=xi)
    assert engine.add_covariance_matrix(xi, D) is engine
    assert engine.contraction(xi(0), xi(0)) == 2
    assert engine.contraction(xi(0), xi(1)) == 3
    assert engine.contraction(xi(1), xi(0)) == 3
    assert engine.contraction(xi(1), xi(1)) == 5


def test_add_covariance_dispatches_vector_noise_to_matrix_helper():
    xi = NoiseField("xi", vector=True, dimension=2)
    engine = WickEngine(noise=xi)
    assert engine.add_covariance(xi, sp.Matrix([[2, 1], [1, 3]])) is engine
    assert _expr(engine.average(xi(0)*xi(1))) == 1


def test_vector_covariance_registration_accepts_positional_field_arguments():
    xi = NoiseField("xi", vector=True, dimension=2)
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_covariance_matrix(xi, sp.Matrix([[1, 2], [2, 3]]), t)
    assert engine.contraction(xi(0, t), xi(1, t)) == 2


def test_vector_covariance_registration_accepts_args_keyword():
    xi = NoiseField("xi", vector=True, dimension=2)
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, sp.eye(2), args=(t,))
    assert engine.contraction(xi(0, t), xi(1, t)) == 0


def test_covariance_matrix_requires_vector_noise():
    xi = NoiseField("xi")
    engine = WickEngine(noise=xi)
    with pytest.raises(TypeError, match="vector"):
        engine.add_covariance_matrix(xi, sp.eye(1))


def test_covariance_matrix_requires_noise_to_be_registered():
    xi = NoiseField("xi", vector=True, dimension=2)
    with pytest.raises(ValueError, match="first"):
        WickEngine().add_covariance_matrix(xi, sp.eye(2))


@pytest.mark.parametrize("bad", [sp.zeros(0, 0), sp.Matrix([[1, 2, 3], [2, 3, 4]])])
def test_covariance_matrix_must_be_nonempty_and_square(bad):
    xi = NoiseField("xi", vector=True)
    with pytest.raises(ValueError, match="non-empty and square"):
        WickEngine(noise=xi).add_covariance_matrix(xi, bad)


def test_covariance_matrix_dimension_must_match_noise_field():
    xi = NoiseField("xi", vector=True, dimension=2)
    with pytest.raises(ValueError, match="dimension"):
        WickEngine(noise=xi).add_covariance_matrix(xi, sp.eye(3))


def test_covariance_matrix_must_be_symmetric():
    xi = NoiseField("xi", vector=True, dimension=2)
    with pytest.raises(ValueError, match="symmetric"):
        WickEngine(noise=xi).add_covariance_matrix(xi, sp.Matrix([[1, 2], [3, 4]]))


def test_covariance_matrix_registration_is_transactional():
    xi = NoiseField("xi", vector=True, dimension=2)
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(0), xi(0), 10)
    before = dict(engine.contractions)
    with pytest.raises(ValueError, match="symmetric"):
        engine.add_covariance_matrix(xi, sp.Matrix([[1, 2], [3, 4]]))
    assert engine.contractions == before


def test_covariance_associated_with_another_noise_is_rejected():
    xi = NoiseField("xi", vector=True, dimension=2)
    eta = NoiseField("eta", vector=True, dimension=2)
    D = NoiseCovariance(sp.eye(2), noise=eta)
    with pytest.raises(ValueError, match="different"):
        WickEngine(noise=xi).add_covariance_matrix(xi, D)


def test_vector_mean_dimension_must_match_covariance_dimension():
    xi = NoiseField("xi", vector=True, mean=[1, 2, 3])
    with pytest.raises(ValueError, match="mean dimension"):
        WickEngine(noise=xi).add_covariance_matrix(xi, sp.eye(2))


# Wick theorem: centered scalar and vector fields

def test_single_centered_field_has_zero_mean():
    xi = NoiseField("xi")
    t = sp.Symbol("t")
    assert _expr(WickEngine(noise=xi).average(xi(t))) == 0


def test_two_field_average_is_registered_covariance():
    xi = NoiseField("xi")
    t, s = sp.symbols("t s")
    C = sp.Symbol("C_ts")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(s), C)
    assert _expr(engine.average(xi(t)*xi(s))) == C


def test_four_field_average_is_sum_of_three_pairings():
    xi = NoiseField("xi")
    t = sp.symbols("t0:4")
    C = sp.symbols("C01 C02 C03 C12 C13 C23")
    engine = WickEngine(noise=xi)
    for (i, j), value in zip(
        [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)], C
    ):
        engine.add_contraction(xi(t[i]), xi(t[j]), value)
    expected = C[0]*C[5] + C[1]*C[4] + C[2]*C[3]
    result = engine.average(sp.prod(xi(ti).expr for ti in t))
    assert sp.expand(result - expected) == 0


def test_six_field_moment_for_independent_unit_gaussians():
    xi = NoiseField("xi")
    t = sp.symbols("t0:3")
    engine = WickEngine(noise=xi)
    for i in range(3):
        for j in range(i, 3):
            covariance = 1 if i == j else 0
            engine.add_contraction(xi(t[i]), xi(t[j]), covariance)
    assert _expr(engine.average(xi(t[0])**2 * xi(t[1])**2 * xi(t[2])**2)) == 1


def test_odd_centered_moment_vanishes_without_contraction_lookup():
    xi = NoiseField("xi")
    t = sp.symbols("t0:3")
    assert _expr(WickEngine(noise=xi).average(xi(t[0])*xi(t[1])*xi(t[2]))) == 0


def test_vector_noise_uses_component_covariance_matrix():
    xi = NoiseField("xi", vector=True, dimension=2)
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, sp.Matrix([[2, 3], [3, 5]]))
    assert _expr(engine.average(xi(0)**2)) == 2
    assert _expr(engine.average(xi(0)*xi(1))) == 3
    assert _expr(engine.average(xi(1)**2)) == 5


def test_mixed_registered_noise_fields_support_cross_covariance():
    xi, eta = NoiseField("xi"), NoiseField("eta")
    engine = WickEngine(noise=xi).register_noise(eta)
    t = sp.Symbol("t")
    engine.add_contraction(xi(t), eta(t), sp.Symbol("K"))
    assert _expr(engine.average(xi(t)*eta(t))) == sp.Symbol("K")


def test_deterministic_prefactors_are_preserved():
    xi = NoiseField("xi")
    t, a = sp.symbols("t a")
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, 4, t)
    assert _expr(engine.average(a*xi(t)**2 + 2)) == 4*a + 2


def test_polynomial_is_expanded_before_wick_contraction_by_default():
    xi = NoiseField("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, 2, t)
    assert _expr(engine.average((xi(t) + 1)**2)) == 3


def test_expand_false_handles_already_expanded_polynomial():
    xi = NoiseField("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, 2, t)
    assert _expr(engine.average(xi(t)**2 + 2*xi(t) + 1, expand=False)) == 3


# Nonzero means

def test_scalar_nonzero_mean_first_second_and_third_moments():
    mu, variance = sp.symbols("mu variance")
    xi = NoiseField("xi", mean=mu)
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, variance, t)
    assert _expr(engine.average(xi(t))) == mu
    assert _expr(engine.average(xi(t)**2)) == mu**2 + variance
    assert _expr(engine.average(xi(t)**3)) == mu**3 + 3*mu*variance


def test_scalar_nonzero_mean_fourth_moment():
    mu, variance = sp.symbols("mu variance")
    xi = NoiseField("xi", mean=mu)
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, variance, t)
    expected = mu**4 + 6*mu**2*variance + 3*variance**2
    assert sp.expand(_expr(engine.average(xi(t)**4)) - expected) == 0


def test_vector_nonzero_mean_adds_mean_product_to_covariance():
    mu0, mu1, c01 = sp.symbols("mu0 mu1 c01")
    xi = NoiseField("xi", vector=True, dimension=2, mean=[mu0, mu1])
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, sp.Matrix([[2, c01], [c01, 3]]))
    assert _expr(engine.average(xi(0)*xi(1))) == mu0*mu1 + c01
    assert _expr(engine.average(xi(1))) == mu1


def test_vector_mean_requires_concrete_component_index():
    n = sp.Symbol("n", integer=True)
    xi = NoiseField("xi", vector=True, dimension=2, mean=[1, 2])
    with pytest.raises(ValueError, match="concrete integer"):
        WickEngine(noise=xi).average(xi(n))


# Invalid field dependence and missing contractions

@pytest.mark.parametrize("builder", [lambda x: sp.sin(x), lambda x: sp.exp(x), lambda x: 1/x])
def test_nonpolynomial_or_negative_noise_dependence_is_rejected(builder):
    xi = NoiseField("xi")
    t = sp.Symbol("t")
    with pytest.raises(ValueError):
        WickEngine(noise=xi).average(builder(xi(t).expr))


def test_unregistered_noise_source_is_rejected():
    xi, eta = NoiseField("xi"), NoiseField("eta")
    with pytest.raises(ValueError, match="not registered"):
        WickEngine(noise=xi).average(eta(sp.Symbol("t")))


def test_noise_inside_another_noise_argument_is_rejected():
    xi = NoiseField("xi")
    t = sp.Symbol("t")
    with pytest.raises(ValueError, match="Composite noise arguments"):
        WickEngine(noise=xi).average(xi(xi(t)))


def test_missing_covariance_for_even_moment_raises():
    xi = NoiseField("xi")
    t, s = sp.symbols("t s")
    with pytest.raises(KeyError, match="No contraction registered"):
        WickEngine(noise=xi).average(xi(t)*xi(s))


def test_cache_is_invalidated_when_covariance_is_updated():
    xi = NoiseField("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, 1, t)
    assert _expr(engine.average(xi(t)**2)) == 1
    assert engine._cache
    engine.add_covariance(xi, 5, t)
    assert engine._cache == {}
    assert _expr(engine.average(xi(t)**2)) == 5


def test_high_order_gaussian_moment_uses_memoized_recurrence():
    xi = NoiseField("xi")
    t = sp.Symbol("t")
    variance = sp.Symbol("v", positive=True)
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, variance, t)
    assert _expr(engine.average(xi(t)**20)) == sp.factorial2(19)*variance**10
    assert len(engine._cache) <= 20


# Wrapper preservation, pairing utility, and display

def test_average_preserves_symbolic_expression_wrapper_and_metadata():
    xi = NoiseField("xi")
    t, a = sp.symbols("t a")
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, 2, t)
    wrapped = SymbolicExpression(xi(t)**2 + a, name="moment", variables=[a])
    result = engine.average(wrapped)
    assert isinstance(result, SymbolicExpression)
    assert result.name == "moment"
    assert result.variables == (a,)
    assert result.expr == a + 2


def test_average_preserves_symbolic_scalar_wrapper():
    xi = NoiseField("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, 2, t)
    wrapped = SymbolicScalar(xi(t)**2, name="variance")
    result = engine.average(wrapped)
    assert isinstance(result, SymbolicScalar)
    assert result.name == "variance"
    assert result.expr == 2


def test_average_preserves_symbolic_vector_and_matrix_wrappers():
    xi = NoiseField("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, 3, t)
    vector = SymbolicVector([xi(t)**2, xi(t)], name="v")
    matrix = SymbolicMatrix([[xi(t)**2, xi(t)], [1, 2]], name="M")
    v_result, m_result = engine.average(vector), engine.average(matrix)
    assert isinstance(v_result, SymbolicVector)
    assert v_result.name == "v"
    assert v_result.expr == sp.Matrix([3, 0])
    assert isinstance(m_result, SymbolicMatrix)
    assert m_result.name == "M"
    assert m_result.expr == sp.Matrix([[3, 0], [1, 2]])


def test_raw_row_and_column_vectors_return_symbolic_vectors():
    xi = NoiseField("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, 2, t)
    col = engine.average(sp.Matrix([xi(t).expr**2, xi(t).expr]))
    row = engine.average(sp.Matrix([[xi(t).expr**2, xi(t).expr]]))
    assert isinstance(col, SymbolicVector)
    assert isinstance(row, SymbolicVector)
    assert col.expr == sp.Matrix([2, 0])
    assert row.expr == sp.Matrix([2, 0])


@pytest.mark.parametrize("n,expected", [(0, 1), (2, 1), (4, 3), (6, 15), (8, 105)])
def test_pairings_count_is_double_factorial(n, expected):
    fields = [sp.Symbol(f"x{i}") for i in range(n)]
    assert len(WickEngine().pairings(fields)) == expected


def test_pairings_of_odd_sequence_are_empty():
    assert WickEngine().pairings([sp.Symbol("x")]) == []


def test_pairings_of_empty_sequence_contains_empty_pairing():
    assert WickEngine().pairings([]) == [[]]


def test_clear_cache_and_display_contractions(capsys):
    xi = NoiseField("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, 2, t)
    engine._cache[()] = sp.Integer(1)
    assert engine.clear_cache() is engine
    assert engine._cache == {}
    assert engine.display_contractions() is engine
    assert "Registered contractions:" in capsys.readouterr().out


def test_average_expand_flag_must_be_boolean():
    with pytest.raises(TypeError, match="expand"):
        WickEngine().average(1, expand=1)

# General covariance rules for arbitrary field arguments

def _vector_white_noise_covariance(xi, k, q, t, s, d):
    """Build a symmetric white-noise covariance template."""
    delta = 2 * sp.pi * d * sp.DiracDelta(k + q) * sp.DiracDelta(t - s)
    return NoiseCovariance(
        [[delta, 0], [0, delta]],
        name="Q",
        noise=xi,
        variables=[k, q, t, s],
        parameters=[d],
    )


def test_general_vector_covariance_rule_handles_arbitrary_arguments():
    xi = NoiseField("xi", vector=True, dimension=2)
    k, q, t, s, p1, p2, tau1, tau2, d = sp.symbols(
        "k q t s p1 p2 tau1 tau2 d"
    )
    Q = _vector_white_noise_covariance(xi, k, q, t, s, d)
    engine = WickEngine(noise=xi)
    engine.set_covariance(Q, left_args=(k, t), right_args=(q, s))

    expected = (
        2 * sp.pi * d
        * sp.DiracDelta(p1 + p2)
        * sp.DiracDelta(tau1 - tau2)
    )
    result = engine.contraction(xi(0, p1, tau1), xi(0, p2, tau2))
    assert sp.simplify(result - expected) == 0


def test_general_vector_covariance_rule_is_independent_of_call_order():
    xi = NoiseField("xi", vector=True, dimension=2)
    k, q, t, s, p1, p2, tau1, tau2, d = sp.symbols(
        "k q t s p1 p2 tau1 tau2 d"
    )
    Q = _vector_white_noise_covariance(xi, k, q, t, s, d)
    engine = WickEngine(noise=xi)
    engine.set_covariance(Q, left_args=(k, t), right_args=(q, s))

    expected = (
        2 * sp.pi * d
        * sp.DiracDelta(p1 + p2)
        * sp.DiracDelta(tau1 - tau2)
    )
    result = engine.contraction(xi(1, p2, tau2), xi(1, p1, tau1))
    assert sp.simplify(result - expected) == 0


def test_general_vector_covariance_rule_selects_component_matrix_entry():
    xi = NoiseField("xi", vector=True, dimension=2)
    k, q, t, s, p1, p2, tau1, tau2 = sp.symbols(
        "k q t s p1 p2 tau1 tau2"
    )
    Q = NoiseCovariance(
        [
            [sp.Symbol("A") * sp.DiracDelta(k + q), sp.Symbol("B") * sp.DiracDelta(k + q)],
            [sp.Symbol("B") * sp.DiracDelta(k + q), sp.Symbol("C") * sp.DiracDelta(k + q)],
        ],
        noise=xi,
    )
    engine = WickEngine(noise=xi)
    engine.set_covariance(Q, left_args=(k, t), right_args=(q, s))

    result = engine.contraction(xi(0, p1, tau1), xi(1, p2, tau2))
    assert result == sp.Symbol("B") * sp.DiracDelta(p1 + p2)


def test_general_covariance_rule_is_used_by_average():
    xi = NoiseField("xi", vector=True, dimension=2)
    k, q, t, s, p1, p2, tau1, tau2, d = sp.symbols(
        "k q t s p1 p2 tau1 tau2 d"
    )
    Q = _vector_white_noise_covariance(xi, k, q, t, s, d)
    engine = WickEngine(noise=xi)
    engine.set_covariance(Q, left_args=(k, t), right_args=(q, s))

    expected = (
        2 * sp.pi * d
        * sp.DiracDelta(p1 + p2)
        * sp.DiracDelta(tau1 - tau2)
    )
    result = engine.average(xi(0, p1, tau1) * xi(0, p2, tau2))
    assert sp.simplify(_expr(result) - expected) == 0


def test_general_covariance_rule_handles_all_pairings_of_four_fields():
    xi = NoiseField("xi", vector=True, dimension=2)
    k, q, t, s, d = sp.symbols("k q t s d")
    p = sp.symbols("p0:4")
    tau = sp.symbols("tau0:4")
    Q = _vector_white_noise_covariance(xi, k, q, t, s, d)
    engine = WickEngine(noise=xi)
    engine.set_covariance(Q, left_args=(k, t), right_args=(q, s))

    fields = [xi(0, p[i], tau[i]) for i in range(4)]
    result = _expr(engine.average(sp.prod(field.expr for field in fields)))

    def covariance(i, j):
        return (
            2 * sp.pi * d
            * sp.DiracDelta(p[i] + p[j])
            * sp.DiracDelta(tau[i] - tau[j])
        )

    expected = (
        covariance(0, 1) * covariance(2, 3)
        + covariance(0, 2) * covariance(1, 3)
        + covariance(0, 3) * covariance(1, 2)
    )
    assert sp.simplify(result - expected) == 0


def test_explicit_contraction_overrides_general_covariance_rule():
    xi = NoiseField("xi", vector=True, dimension=2)
    k, q, t, s, p1, p2, tau1, tau2 = sp.symbols(
        "k q t s p1 p2 tau1 tau2"
    )
    Q = NoiseCovariance(sp.eye(2) * sp.DiracDelta(k + q), noise=xi)
    engine = WickEngine(noise=xi)
    engine.set_covariance(Q, left_args=(k, t), right_args=(q, s))

    first = xi(0, p1, tau1)
    second = xi(0, p2, tau2)
    engine.add_contraction(first, second, sp.Symbol("explicit"))
    assert engine.contraction(first, second) == sp.Symbol("explicit")


def test_set_covariance_infers_noise_from_noise_covariance():
    xi = NoiseField("xi", vector=True, dimension=2)
    k, q, t, s = sp.symbols("k q t s")
    Q = NoiseCovariance(
        sp.eye(2) * sp.DiracDelta(k + q) * sp.DiracDelta(t - s),
        noise=xi,
    )
    engine = WickEngine(noise=xi)
    assert engine.set_covariance(
        Q, left_args=(k, t), right_args=(q, s)
    ) is engine
    assert xi.function in engine.covariance_rules


def test_general_scalar_covariance_rule_handles_arbitrary_arguments():
    xi = NoiseField("xi")
    k, q, t, s, p1, p2, tau1, tau2, d = sp.symbols(
        "k q t s p1 p2 tau1 tau2 d"
    )
    covariance = (
        d * sp.DiracDelta(k + q) * sp.DiracDelta(t - s)
    )
    engine = WickEngine(noise=xi)
    engine.set_covariance(
        covariance,
        noise=xi,
        left_args=(k, t),
        right_args=(q, s),
    )

    expected = d * sp.DiracDelta(p1 + p2) * sp.DiracDelta(tau1 - tau2)
    assert sp.simplify(
        engine.contraction(xi(p1, tau1), xi(p2, tau2)) - expected
    ) == 0


def test_general_covariance_rule_requires_registered_noise():
    xi = NoiseField("xi", vector=True, dimension=2)
    eta = NoiseField("eta", vector=True, dimension=2)
    k, q, t, s = sp.symbols("k q t s")
    Q = NoiseCovariance(sp.eye(2), noise=eta)
    engine = WickEngine(noise=xi)

    with pytest.raises(ValueError, match="Register this NoiseField"):
        engine.set_covariance(Q, left_args=(k, t), right_args=(q, s))


def test_general_covariance_rule_requires_distinct_formal_symbols():
    xi = NoiseField("xi")
    k, t = sp.symbols("k t")
    engine = WickEngine(noise=xi)

    with pytest.raises(ValueError, match="must be distinct"):
        engine.set_covariance(1, noise=xi, left_args=(k,), right_args=(k,))


def test_general_covariance_rule_requires_matching_argument_counts():
    xi = NoiseField("xi")
    k, q, t = sp.symbols("k q t")
    engine = WickEngine(noise=xi)

    with pytest.raises(ValueError, match="same number"):
        engine.set_covariance(1, noise=xi, left_args=(k, t), right_args=(q,))


def test_general_covariance_rule_rejects_non_symmetric_template():
    xi = NoiseField("xi")
    k, q = sp.symbols("k q")
    engine = WickEngine(noise=xi)
    engine.set_covariance(k, noise=xi, left_args=(k,), right_args=(q,))

    with pytest.raises(ValueError, match="must be symmetric"):
        engine.contraction(xi(1), xi(2))


def test_setting_general_covariance_clears_moment_cache():
    xi = NoiseField("xi")
    k, q = sp.symbols("k q")
    engine = WickEngine(noise=xi)
    engine._cache[(sp.Integer(1),)] = sp.Integer(1)

    engine.set_covariance(k + q, noise=xi, left_args=(k,), right_args=(q,))
    assert engine._cache == {}
