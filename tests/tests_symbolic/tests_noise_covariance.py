"""Tests for tntlib.symbolic.noise_covariance.NoiseCovariance."""
import pytest
import sympy as sp

from tntlib.symbolic.noise_covariance import NoiseCovariance
from tntlib.symbolic.noise_field import NoiseField
from tntlib.symbolic.expressions import SymbolicMatrix


def test_construction_from_sympy_matrix():
    source = sp.Matrix([[1, 2], [2, 3]])
    D = NoiseCovariance(source)
    assert isinstance(D, NoiseCovariance)
    assert D.expr == source
    assert D.shape == (2, 2)
    assert D.dimension == 2
    assert D.name == "Noise covariance"


def test_construction_from_nested_lists_and_custom_name():
    D = NoiseCovariance([[1, 2], [2, 4]], name="D")
    assert D.expr == sp.Matrix([[1, 2], [2, 4]])
    assert D.name == "D"


def test_construction_from_symbolic_matrix():
    source = SymbolicMatrix([[1, 2], [2, 3]], name="source")
    assert NoiseCovariance(source).expr == source.expr


@pytest.mark.parametrize("invalid", [[], [[]], sp.zeros(0, 0)])
def test_empty_covariance_is_rejected(invalid):
    with pytest.raises(ValueError, match="cannot be empty"):
        NoiseCovariance(invalid)


@pytest.mark.parametrize("invalid", [[[1, 2, 3], [2, 3, 4]], [[1], [2], [3]]])
def test_nonsquare_covariance_is_rejected(invalid):
    with pytest.raises(ValueError, match="must be square"):
        NoiseCovariance(invalid)


def test_one_by_one_covariance_is_valid():
    assert NoiseCovariance([[sp.Symbol("d")]]).dimension == 1


def test_covariance_accepts_variable_and_parameter_metadata():
    k, gamma = sp.symbols("k gamma")
    D = NoiseCovariance([[k, gamma], [gamma, k + gamma]], variables=[k], parameters=[gamma])
    assert D.variables == (k,)
    assert D.parameters == (gamma,)


def test_covariance_accepts_metadata_symbols_absent_from_expression():
    k, q = sp.symbols("k q")
    D = NoiseCovariance([[k, 0], [0, 1]], variables=[k], parameters=[q])
    assert D.variables == (k,)
    assert D.parameters == (q,)


def test_noise_association_requires_noise_field():
    with pytest.raises(TypeError, match="NoiseField"):
        NoiseCovariance(sp.eye(2)).set_noise(object())


def test_noise_association_checks_vector_dimension():
    eta = NoiseField("eta", vector=True, dimension=2)
    with pytest.raises(ValueError, match="dimension must match"):
        NoiseCovariance(sp.eye(3)).set_noise(eta)


def test_set_noise_establishes_reciprocal_link():
    eta = NoiseField("eta", vector=True, dimension=2)
    D = NoiseCovariance(sp.eye(2))
    assert D.set_noise(eta) is D
    assert D.noise is eta
    assert eta.covariance is D


def test_constructor_can_associate_noise():
    eta = NoiseField("eta", vector=True, dimension=2)
    D = NoiseCovariance(sp.eye(2), noise=eta)
    assert D.noise is eta
    assert eta.covariance is D


def test_scalar_noise_association_does_not_impose_dimension():
    xi = NoiseField("xi")
    D = NoiseCovariance([[sp.Symbol("D")]])
    D.set_noise(xi)
    assert D.noise is xi


def test_reargumenting_preserves_noise_association_and_type():
    k, t = sp.symbols("k t")
    eta = NoiseField("eta", vector=True, dimension=2)
    D = NoiseCovariance([[k, 0], [0, k + 1]], variables=[k], noise=eta)
    shifted = D(t)
    assert isinstance(shifted, NoiseCovariance)
    assert shifted.expr == sp.Matrix([[t, 0], [0, t + 1]])
    assert shifted.noise is eta
    assert eta.covariance is shifted


def test_matrix_operations_preserve_type_and_noise_association():
    eta = NoiseField("eta", vector=True, dimension=2)
    k = sp.Symbol("k")
    D = NoiseCovariance([[k, 0], [0, k + 1]], variables=[k], noise=eta)
    for result in (D.copy(), D.simplify(), D.expand(), D.T, D.H):
        assert isinstance(result, NoiseCovariance)
        assert result.noise is eta


def test_substitution_prunes_metadata():
    k, gamma = sp.symbols("k gamma")
    D = NoiseCovariance([[k, 0], [0, gamma]], variables=[k], parameters=[gamma])
    result = D.sub({gamma: 0})
    assert isinstance(result, NoiseCovariance)
    assert result.variables == (k,)
    assert result.parameters == ()


def test_substitution_removes_replaced_parameter_from_metadata():
    k, gamma = sp.symbols("k gamma")
    D = NoiseCovariance([[k, 0], [0, gamma]], variables=[k], parameters=[gamma])
    result = D.sub({gamma: 0})
    assert isinstance(result, NoiseCovariance)
    assert result.variables == (k,)
    assert result.parameters == ()


def test_substitution_transfers_parameter_metadata_to_replacement_symbol():
    k, gamma, delta = sp.symbols("k gamma delta")
    D = NoiseCovariance([[k, 0], [0, gamma]], variables=[k], parameters=[gamma])
    result = D.sub({gamma: delta})
    assert result.variables == (k,)
    assert result.parameters == (delta,)


def test_substitution_transfers_variable_metadata_to_replacement_symbols():
    k, q, r = sp.symbols("k q r")
    D = NoiseCovariance([[k, 0], [0, k**2]], variables=[k])
    result = D.sub({k: q + r})
    assert result.variables == (q, r)
    assert result.parameters == ()


def test_substitution_preserves_noise_association():
    gamma = sp.Symbol("gamma")
    eta = NoiseField("eta", vector=True, dimension=2)
    D = NoiseCovariance([[gamma, 0], [0, gamma]], parameters=[gamma], noise=eta)
    result = D.sub({gamma: 1})
    assert isinstance(result, NoiseCovariance)
    assert result.noise is eta
    assert result.parameters == ()


def test_hermitian_positive_matrix_is_diagnosed():
    D = NoiseCovariance([[2, sp.I], [-sp.I, 3]])
    assert D.is_hermitian is True
    assert D.check_hermitian() is True
    assert D.is_positive_semidefinite is True


def test_nonhermitian_matrix_is_diagnosed():
    D = NoiseCovariance([[1, 2], [0, 1]])
    assert D.is_hermitian is False
    assert D.check_hermitian() is False


def test_hermiticity_check_simplifies_symbolic_entries():
    x = sp.Symbol("x", real=True)
    D = NoiseCovariance([[1, x**2 - 1], [(x - 1)*(x + 1), 2]])
    assert D.check_hermitian(simplify=True) is True


def test_hermiticity_check_can_return_unknown():
    z = sp.Symbol("z")
    assert NoiseCovariance([[z]]).check_hermitian() is None


def test_hermiticity_without_simplification_can_be_unknown():
    x = sp.Symbol("x", real=True)
    D = NoiseCovariance([[1, x**2 - 1], [(x - 1)*(x + 1), 2]])
    assert D.check_hermitian(simplify=False) is None
    assert D.check_hermitian(simplify=True) is True


def test_indefinite_matrix_is_not_positive_semidefinite():
    assert NoiseCovariance([[1, 2], [2, 1]]).is_positive_semidefinite is False


def test_symbolic_positive_semidefiniteness_may_be_undetermined():
    a = sp.Symbol("a")
    assert NoiseCovariance([[a]]).is_positive_semidefinite is None


def test_linear_algebra_and_display(capsys):
    D = NoiseCovariance([[2, 0], [0, 4]], name="D")
    assert D.det.expr == 8
    assert D.trace.expr == 6
    assert D.inv.expr == sp.diag(sp.Rational(1, 2), sp.Rational(1, 4))
    assert D.display() is D
    assert "D" in capsys.readouterr().out
    assert D.tolatex()
