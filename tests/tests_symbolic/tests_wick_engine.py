"""Comprehensive tests for the symbolic Gaussian Wick engine.

Run from the repository root:
    pytest -v tests/tests_symbolic/tests_wick_engine.py
"""

import pytest
import sympy as sp

from tntlib.symbolic.expressions import (
    SymbolicExpression,
    SymbolicVector,
    SymbolicMatrix,
)
from tntlib.symbolic.noise import Noise
from tntlib.symbolic.wick_engine import WickEngine


# =============================================================================
# Scalar noise and direct contractions
# =============================================================================

def test_engine_registers_scalar_noise():
    xi = Noise("xi")
    engine = WickEngine(noise=xi)

    assert engine.field == xi.function
    assert engine.fields[xi.function] is xi


def test_default_legacy_field_is_available():
    engine = WickEngine(field_name="Psi")
    k, t = sp.symbols("k t")

    assert engine.field_at(k, t) == sp.Function("Psi")(k, t)


def test_field_at_uses_primary_noise_object():
    t = sp.Symbol("t")
    xi = Noise("xi")
    engine = WickEngine(noise=xi)

    assert engine.field_at(t) == xi(t)


def test_register_multiple_noise_fields():
    xi, eta = Noise("xi"), Noise("eta")
    engine = WickEngine(noise=xi).register_noise(eta)

    assert engine.fields[xi.function] is xi
    assert engine.fields[eta.function] is eta


def test_duplicate_noise_name_with_different_object_is_rejected():
    engine = WickEngine(noise=Noise("xi"))

    with pytest.raises(ValueError, match="already registered"):
        engine.register_noise(Noise("xi"))


def test_noise_can_replace_legacy_default_field_placeholder():
    engine = WickEngine(field_name="xi")
    xi = Noise("xi")

    assert engine.register_noise(xi) is engine
    assert engine.fields[xi.function] is xi
    assert engine.field_at(1) == xi(1)


def test_register_noise_rejects_non_noise():
    with pytest.raises(TypeError, match="Noise instance"):
        WickEngine().register_noise(object())


def test_add_contraction_requires_registered_fields():
    xi = Noise("xi")
    engine = WickEngine(noise=xi)
    t = sp.Symbol("t")

    with pytest.raises(ValueError, match="registered"):
        engine.add_contraction(sp.Function("other")(t), xi(t), 1)


def test_add_contraction_rejects_matrix_covariance():
    xi = Noise("xi")
    engine = WickEngine(noise=xi)
    t = sp.Symbol("t")

    with pytest.raises(TypeError, match="scalar"):
        engine.add_contraction(xi(t), xi(t), sp.eye(2))


def test_contraction_pair_is_unordered_for_classical_fields():
    xi, eta = Noise("xi"), Noise("eta")
    engine = WickEngine(noise=xi).register_noise(eta)
    t = sp.Symbol("t")

    engine.add_contraction(xi(t), eta(t), 3)

    assert engine.contraction(eta(t), xi(t)) == 3


def test_missing_contraction_raises_clear_key_error():
    xi = Noise("xi")
    engine = WickEngine(noise=xi)
    t, s = sp.symbols("t s")

    with pytest.raises(KeyError, match="No contraction registered"):
        engine.contraction(xi(t), xi(s))


# =============================================================================
# Vector covariance matrix registration
# =============================================================================

def test_register_vector_covariance_matrix():
    xi = Noise("xi", vector=True, dimension=2)
    C = sp.Matrix([[2, 3], [3, 5]])
    engine = WickEngine(noise=xi)

    returned = engine.add_covariance_matrix(xi, C)

    assert returned is engine
    assert engine.contraction(xi(0), xi(0)) == 2
    assert engine.contraction(xi(0), xi(1)) == 3
    assert engine.contraction(xi(1), xi(0)) == 3
    assert engine.contraction(xi(1), xi(1)) == 5


def test_register_covariance_matrix_with_common_field_arguments():
    xi = Noise("xi", vector=True, dimension=2)
    t = sp.Symbol("t")
    C = sp.Matrix([[1, sp.Symbol("c")], [sp.Symbol("c"), 2]])
    engine = WickEngine(noise=xi)

    engine.add_covariance_matrix(xi, C, t)

    assert engine.contraction(xi(0, t), xi(1, t)) == sp.Symbol("c")


def test_register_covariance_alias():
    xi = Noise("xi", vector=True, dimension=2)
    engine = WickEngine(noise=xi)

    assert engine.register_covariance(xi, sp.eye(2)) is engine


def test_covariance_matrix_requires_vector_noise():
    xi = Noise("xi")
    engine = WickEngine(noise=xi)

    with pytest.raises(TypeError, match="vector Noise"):
        engine.add_covariance_matrix(xi, sp.eye(1))


def test_covariance_matrix_requires_registered_noise():
    xi = Noise("xi", vector=True, dimension=2)
    engine = WickEngine()

    with pytest.raises(ValueError, match="first"):
        engine.add_covariance_matrix(xi, sp.eye(2))


@pytest.mark.parametrize(
    "covariance",
    [
        sp.Matrix([[1, 2, 3], [2, 3, 4]]),
        sp.zeros(0, 0),
    ],
)
def test_covariance_matrix_must_be_nonempty_and_square(covariance):
    xi = Noise("xi", vector=True)
    engine = WickEngine(noise=xi)

    with pytest.raises(ValueError, match="non-empty and square"):
        engine.add_covariance_matrix(xi, covariance)


def test_covariance_matrix_dimension_must_match_noise():
    xi = Noise("xi", vector=True, dimension=2)
    engine = WickEngine(noise=xi)

    with pytest.raises(ValueError, match="dimension"):
        engine.add_covariance_matrix(xi, sp.eye(3))


def test_covariance_matrix_must_be_symmetric():
    xi = Noise("xi", vector=True, dimension=2)
    engine = WickEngine(noise=xi)

    with pytest.raises(ValueError, match="symmetric"):
        engine.add_covariance_matrix(xi, sp.Matrix([[1, 2], [3, 4]]))


# =============================================================================
# Wick's theorem: centered scalar and vector fields
# =============================================================================

def test_average_single_centered_field_is_zero():
    xi = Noise("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(t), sp.Symbol("C"))

    assert engine.average(xi(t)) == 0


def test_average_two_fields():
    xi = Noise("xi")
    t, s = sp.symbols("t s")
    C = sp.Symbol("C_ts")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(s), C)

    assert engine.average(xi(t) * xi(s)) == C


def test_average_four_fields_gives_three_pairings():
    xi = Noise("xi")
    t = sp.symbols("t0:4")
    C = sp.symbols("C01 C02 C03 C12 C13 C23")
    engine = WickEngine(noise=xi)

    for (i, j), covariance in zip(
        [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
        C,
    ):
        engine.add_contraction(xi(t[i]), xi(t[j]), covariance)

    result = engine.average(sp.prod(xi(value) for value in t))
    expected = C[0] * C[5] + C[1] * C[4] + C[2] * C[3]

    assert sp.expand(result - expected) == 0


def test_average_six_fields():
    xi = Noise("xi")
    t = sp.symbols("t0:6")
    engine = WickEngine(noise=xi)

    # Independent unit-variance samples: diagonal covariance is one,
    # and all cross-covariances are zero.
    for i in range(6):
        for j in range(i, 6):
            engine.add_contraction(xi(t[i]), xi(t[j]), 1 if i == j else 0)

    result = engine.average(xi(t[0])**2 * xi(t[1])**2 * xi(t[2])**2)

    assert result == 1


def test_odd_centered_moment_vanishes_without_registered_contractions():
    xi = Noise("xi")
    t = sp.symbols("t0:3")
    engine = WickEngine(noise=xi)

    assert engine.average(xi(t[0]) * xi(t[1]) * xi(t[2])) == 0


def test_average_odd_centered_moment_vanishes():
    xi = Noise("xi")
    t = sp.symbols("t0:3")
    engine = WickEngine(noise=xi)

    for i in range(3):
        for j in range(i, 3):
            engine.add_contraction(xi(t[i]), xi(t[j]), 1)

    assert engine.average(xi(t[0]) * xi(t[1]) * xi(t[2])) == 0


def test_vector_expression_uses_covariance_matrix():
    xi = Noise("xi", vector=True, dimension=2)
    C = sp.Matrix([[2, 3], [3, 5]])
    engine = WickEngine(noise=xi)
    engine.add_covariance_matrix(xi, C)

    assert engine.average(xi(0) * xi(1)) == 3
    assert engine.average(xi(0)**2) == 2
    assert engine.average(xi(1)**2) == 5


def test_average_mixed_registered_noise_fields():
    xi, eta = Noise("xi"), Noise("eta")
    engine = WickEngine(noise=xi).register_noise(eta)
    t = sp.Symbol("t")
    engine.add_contraction(xi(t), eta(t), sp.Symbol("C"))

    assert engine.average(xi(t) * eta(t)) == sp.Symbol("C")


def test_average_expression_with_deterministic_prefactor():
    xi = Noise("xi")
    t = sp.Symbol("t")
    a = sp.Symbol("a")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(t), 4)

    assert engine.average(a * xi(t)**2 + 2) == 4*a + 2


def test_average_expands_polynomial_expression():
    xi = Noise("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(t), 2)

    assert engine.average((xi(t) + 1)**2) == 3


def test_average_expand_false_for_expanded_expression():
    xi = Noise("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(t), 2)

    expression = xi(t)**2 + 2*xi(t) + 1
    assert engine.average(expression, expand=False) == 3


# =============================================================================
# Nonzero Gaussian means
# =============================================================================

def test_scalar_nonzero_mean_and_variance():
    mu, variance = sp.symbols("mu variance")
    xi = Noise("xi", mean=mu)
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(t), variance)

    assert engine.average(xi(t)) == mu
    assert engine.average(xi(t)**2) == mu**2 + variance


def test_nonzero_mean_third_moment():
    mu, variance = sp.symbols("mu variance")
    xi = Noise("xi", mean=mu)
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(t), variance)

    assert engine.average(xi(t)**3) == mu**3 + 3*mu*variance


def test_vector_nonzero_mean():
    xi = Noise("xi", vector=True, dimension=2, mean=[1, 2])
    C = sp.Matrix([[3, 4], [4, 5]])
    engine = WickEngine(noise=xi)
    engine.add_covariance_matrix(xi, C)

    assert engine.average(xi(0)**2) == 4
    assert engine.average(xi(0)*xi(1)) == 6


# =============================================================================
# Invalid noise dependence and missing contractions
# =============================================================================

@pytest.mark.parametrize(
    "expression",
    [
        lambda x: sp.sin(x),
        lambda x: 1 / x,
        lambda x: sp.exp(x),
    ],
)
def test_rejects_nonlinear_or_negative_noise_occurrences(expression):
    xi = Noise("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    x = xi(t)

    with pytest.raises(ValueError, match="noise fields|nonnegative integer"):
        engine.average(expression(x))


def test_missing_pair_contraction_raises():
    xi = Noise("xi")
    t, s = sp.symbols("t s")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(t), 1)

    with pytest.raises(KeyError, match="No contraction registered"):
        engine.average(xi(t)*xi(s))


def test_cache_is_cleared_after_new_contraction():
    xi = Noise("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(t), 1)

    assert engine.average(xi(t)**2) == 1
    assert engine._cache

    engine.add_contraction(xi(t), xi(t), 5)

    assert engine._cache == {}
    assert engine.average(xi(t)**2) == 5


def test_cache_is_cleared_after_registering_noise():
    xi = Noise("xi")
    engine = WickEngine(noise=xi)
    engine._cache[(sp.Integer(1),)] = sp.Integer(1)

    engine.register_noise(Noise("eta"))

    assert engine._cache == {}


# =============================================================================
# Matrix/vector wrapper preservation
# =============================================================================

def test_average_preserves_symbolic_expression_wrapper():
    xi = Noise("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(t), 2)
    expression = SymbolicExpression(xi(t)**2, name="second moment")

    result = engine.average(expression)

    assert isinstance(result, SymbolicExpression)
    assert result.name == "second moment"
    assert result.expr == 2


def test_average_preserves_symbolic_vector_wrapper():
    xi = Noise("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(t), 3)
    expression = SymbolicVector([xi(t)**2, xi(t)])

    result = engine.average(expression)

    assert isinstance(result, SymbolicVector)
    assert result.expr == sp.Matrix([3, 0])


def test_average_preserves_symbolic_matrix_wrapper():
    xi = Noise("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(t), 3)
    expression = SymbolicMatrix([[xi(t)**2, xi(t)], [1, 2]])

    result = engine.average(expression)

    assert isinstance(result, SymbolicMatrix)
    assert result.expr == sp.Matrix([[3, 0], [1, 2]])


def test_average_raw_column_vector_returns_symbolic_vector():
    xi = Noise("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(t), 2)

    result = engine.average(sp.Matrix([xi(t)**2, xi(t)]))

    assert isinstance(result, SymbolicVector)
    assert result.expr == sp.Matrix([2, 0])


def test_average_raw_row_vector_returns_symbolic_vector():
    xi = Noise("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(t), 2)

    result = engine.average(sp.Matrix([[xi(t)**2, xi(t)]]))

    assert isinstance(result, SymbolicVector)
    assert result.expr == sp.Matrix([2, 0])


# =============================================================================
# Pairing utility and display
# =============================================================================

@pytest.mark.parametrize(
    "n,expected_count",
    [(0, 1), (2, 1), (4, 3), (6, 15), (8, 105)],
)
def test_pairings_count(n, expected_count):
    fields = [sp.Symbol(f"x{i}") for i in range(n)]
    engine = WickEngine()

    assert len(engine.pairings(fields)) == expected_count


def test_pairings_of_odd_number_is_empty():
    engine = WickEngine()
    assert engine.pairings([sp.Symbol("x")]) == []


def test_clear_cache_returns_engine():
    engine = WickEngine()
    engine._cache[()] = 1

    assert engine.clear_cache() is engine
    assert engine._cache == {}


def test_display_contractions(capsys):
    xi = Noise("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(t), xi(t), 2)

    returned = engine.display_contractions()
    output = capsys.readouterr().out

    assert returned is engine
    assert "Registered contractions:" in output
    assert "2" in output


def test_expand_argument_must_be_boolean():
    engine = WickEngine()

    with pytest.raises(TypeError, match="expand"):
        engine.average(1, expand=1)


# =============================================================================
# Convenience covariance registration and non-centred Gaussian moments
# =============================================================================

def test_add_covariance_registers_scalar_noise_variance():
    xi = Noise("xi")
    t = sp.Symbol("t")
    variance = sp.Symbol("sigma2")
    engine = WickEngine(noise=xi)

    returned = engine.add_covariance(xi, variance, args=(t,))

    assert returned is engine
    assert engine.average(xi(t)**2) == variance


def test_add_covariance_accepts_scalar_arguments_positionally():
    xi = Noise("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)

    engine.add_covariance(xi, 7, t)

    assert engine.average(xi(t)**2) == 7


def test_add_covariance_dispatches_vector_matrix():
    xi = Noise("xi", vector=True, dimension=2)
    C = sp.Matrix([[2, 1], [1, 3]])
    engine = WickEngine(noise=xi)

    assert engine.add_covariance(xi, C) is engine
    assert engine.average(xi(0) * xi(1)) == 1


def test_add_covariance_matrix_accepts_keyword_args():
    xi = Noise("xi", vector=True, dimension=2)
    t = sp.Symbol("t")
    C = sp.Matrix([[2, 1], [1, 3]])
    engine = WickEngine(noise=xi)

    engine.add_covariance_matrix(xi, C, args=(t,))

    assert engine.average(xi(0, t) * xi(1, t)) == 1


def test_add_covariance_rejects_conflicting_argument_styles():
    xi = Noise("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)

    with pytest.raises(TypeError, match="positionally or with args"):
        engine.add_covariance(xi, 1, t, args=(t,))


def test_vector_mean_dimension_must_match_covariance_matrix():
    xi = Noise("xi", vector=True, mean=[1, 2, 3])
    engine = WickEngine(noise=xi)

    with pytest.raises(ValueError, match="mean dimension"):
        engine.add_covariance_matrix(xi, sp.eye(2))


def test_nonzero_mean_fourth_moment():
    mu, variance = sp.symbols("mu variance")
    xi = Noise("xi", mean=mu)
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, variance, args=(t,))

    expected = mu**4 + 6*mu**2*variance + 3*variance**2
    assert sp.expand(engine.average(xi(t)**4) - expected) == 0


def test_vector_nonzero_mean_and_covariance_matrix():
    mu0, mu1, c01 = sp.symbols("mu0 mu1 c01")
    xi = Noise("xi", vector=True, dimension=2, mean=[mu0, mu1])
    C = sp.Matrix([[2, c01], [c01, 3]])
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, C)

    assert engine.average(xi(0) * xi(1)) == mu0*mu1 + c01
    assert engine.average(xi(1)) == mu1


# =============================================================================
# Larger moments and mixed vector contractions
# =============================================================================

def test_twenty_identical_fields_use_memoized_wick_recurrence():
    xi = Noise("xi")
    t = sp.Symbol("t")
    variance = sp.Symbol("v", positive=True)
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, variance, args=(t,))

    # E[X^20] = 19!! * variance^10 for a centered Gaussian.
    expected = sp.factorial2(19) * variance**10
    assert engine.average(xi(t)**20) == expected
    assert len(engine._cache) <= 20


def test_four_vector_components_generate_three_pairings():
    xi = Noise("xi", vector=True, dimension=3)
    C = sp.Matrix([
        [1, 2, 3],
        [2, 5, 7],
        [3, 7, 11],
    ])
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, C)

    expression = xi(0) * xi(1) * xi(1) * xi(2)
    expected = C[0, 1]*C[1, 2] + C[0, 1]*C[1, 2] + C[1, 1]*C[0, 2]

    assert engine.average(expression) == expected


def test_multiple_registered_vector_noise_fields_and_cross_covariance():
    xi = Noise("xi", vector=True, dimension=2)
    eta = Noise("eta", vector=True, dimension=2)
    engine = WickEngine(noise=xi).register_noise(eta)

    engine.add_contraction(xi(0), eta(1), sp.Symbol("K01"))
    engine.add_contraction(xi(1), eta(0), sp.Symbol("K10"))

    assert engine.average(xi(0)*eta(1)) == sp.Symbol("K01")
    assert engine.average(xi(1)*eta(0)) == sp.Symbol("K10")


def test_covariance_matrix_registration_is_transactional():
    xi = Noise("xi", vector=True, dimension=2)
    engine = WickEngine(noise=xi)
    engine.add_contraction(xi(0), xi(0), 10)
    before = dict(engine.contractions)

    with pytest.raises(ValueError, match="symmetric"):
        engine.add_covariance_matrix(xi, sp.Matrix([[1, 2], [3, 4]]))

    assert engine.contractions == before


def test_unregistered_nested_noise_call_is_rejected():
    xi = Noise("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)

    with pytest.raises(ValueError, match="Composite noise arguments"):
        engine.average(xi(xi(t)))


def test_average_can_be_called_repeatedly_after_covariance_update():
    xi = Noise("xi")
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)

    engine.add_covariance(xi, 2, args=(t,))
    assert engine.average(xi(t)**2) == 2

    engine.add_covariance(xi, 5, args=(t,))
    assert engine.average(xi(t)**2) == 5


def test_pairings_return_all_three_four_field_pairings():
    fields = sp.symbols("x0:4")
    result = WickEngine().pairings(fields)

    assert len(result) == 3
    assert all(len(pairing) == 2 for pairing in result)


def test_mean_only_singleton_moment_does_not_require_covariance():
    xi = Noise("xi", mean=sp.Symbol("mu"))
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)

    assert engine.average(xi(t)) == sp.Symbol("mu")


def test_nonzero_mean_odd_moment_does_not_vanish():
    mu, variance = sp.symbols("mu variance")
    xi = Noise("xi", mean=mu)
    t = sp.Symbol("t")
    engine = WickEngine(noise=xi)
    engine.add_covariance(xi, variance, args=(t,))

    assert engine.average(xi(t)**3) == mu**3 + 3*mu*variance
