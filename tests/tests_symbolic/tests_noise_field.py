"""Tests for tntlib.symbolic.noise_field.NoiseField."""
import pytest
import sympy as sp

from tntlib.symbolic.noise_field import NoiseField
from tntlib.symbolic.noise_covariance import NoiseCovariance
from tntlib.symbolic.expressions import SymbolicExpression, SymbolicScalar, SymbolicVector


def test_default_scalar_noise_field():
    xi = NoiseField()
    assert (xi.name, xi.vector, xi.dimension, xi.mean, xi.covariance) == ("xi", False, None, None, None)
    assert xi.function(sp.Symbol("t")) == sp.Function("xi")(sp.Symbol("t"))
    assert xi.function._noise_field is xi


@pytest.mark.parametrize("name", ["", "not a name", "x-y", "1xi", "class"])
def test_invalid_names_are_rejected(name):
    with pytest.raises(ValueError, match="valid identifier"):
        NoiseField(name)


def test_non_string_name_is_rejected():
    with pytest.raises(TypeError, match="name must be a string"):
        NoiseField(sp.Symbol("xi"))


def test_unicode_identifier_is_accepted():
    t = sp.Symbol("t")
    assert NoiseField("ξ")(t).expr == sp.Function("ξ")(t)


def test_vector_selector_must_be_boolean():
    with pytest.raises(TypeError, match="vector must be a boolean"):
        NoiseField("eta", vector=1)


@pytest.mark.parametrize("dimension", [0, -1, 1.5, True, "3"])
def test_invalid_vector_dimensions_are_rejected(dimension):
    with pytest.raises(ValueError, match="positive integer"):
        NoiseField("eta", vector=True, dimension=dimension)


def test_dimension_is_only_valid_for_vector_noise():
    with pytest.raises(ValueError, match="only meaningful"):
        NoiseField("xi", dimension=2)


def test_repr_identifies_geometry():
    assert "kind='scalar'" in repr(NoiseField("xi"))
    assert "kind='vector'" in repr(NoiseField("eta", vector=True, dimension=2))


def test_scalar_call_returns_symbolic_scalar():
    t = sp.Symbol("t")
    value = NoiseField("xi")(t)
    assert isinstance(value, SymbolicScalar)
    assert value.expr == sp.Function("xi")(t)
    assert value.name == "xi"


def test_scalar_call_accepts_multiple_and_zero_arguments():
    xi = NoiseField("xi")
    t, k = sp.symbols("t k")
    assert xi(t, k).expr == sp.Function("xi")(t, k)
    assert xi().expr == sp.Function("xi")()


def test_scalar_call_unwraps_symbolic_arguments():
    t = sp.Symbol("t")
    assert NoiseField("xi")(SymbolicExpression(t)).expr == sp.Function("xi")(t)


def test_metadata_is_inferred_from_composite_arguments():
    t, s, k = sp.symbols("t s k")
    value = NoiseField("xi")(k, t - s)
    assert set(value.variables) == {k, t, s}


def test_explicit_metadata_overrides_inference():
    t, k = sp.symbols("t k")
    value = NoiseField("xi")(k, t, variables=[t], parameters=[k])
    assert value.variables == (t,)
    assert value.parameters == (k,)


def test_vector_call_returns_one_symbolic_scalar_component():
    k, t = sp.symbols("k t")
    value = NoiseField("eta", vector=True, dimension=3)(1, k, t)
    assert isinstance(value, SymbolicScalar)
    assert value.expr == sp.Function("eta")(1, k, t)
    assert value.name == "eta_1"


def test_vector_call_requires_component_index():
    with pytest.raises(ValueError, match="requires a component index"):
        NoiseField("eta", vector=True)()


@pytest.mark.parametrize("index", [-1, 3])
def test_vector_component_bounds_are_checked(index):
    with pytest.raises(IndexError, match="outside"):
        NoiseField("eta", vector=True, dimension=3)(index, sp.Symbol("t"))


@pytest.mark.parametrize("index", [sp.Rational(1, 2), sp.sqrt(2)])
def test_noninteger_numeric_component_indices_are_rejected(index):
    with pytest.raises(ValueError, match="must be an integer"):
        NoiseField("eta", vector=True, dimension=3)(index, sp.Symbol("t"))


def test_boolean_component_index_is_rejected():
    with pytest.raises(TypeError, match="boolean"):
        NoiseField("eta", vector=True, dimension=2)(True, sp.Symbol("t"))


def test_symbolic_integer_component_index_is_allowed():
    n = sp.Symbol("n", integer=True)
    assert NoiseField("eta", vector=True, dimension=3)(n, sp.Symbol("t")).expr == sp.Function("eta")(n, sp.Symbol("t"))


def test_symbolic_noninteger_component_index_is_rejected():
    n = sp.Symbol("n", integer=False)
    with pytest.raises(ValueError, match="must be an integer"):
        NoiseField("eta", vector=True, dimension=3)(n, sp.Symbol("t"))


def test_component_method_evaluates_with_arguments():
    t = sp.Symbol("t")
    value = NoiseField("eta", vector=True, dimension=2).component(1, t)
    assert isinstance(value, SymbolicScalar)
    assert value.expr == sp.Function("eta")(1, t)


def test_component_method_without_arguments_returns_callable_handle():
    t = sp.Symbol("t")
    component = NoiseField("eta", vector=True, dimension=2).component(1)
    assert component(t).expr == sp.Function("eta")(1, t)
    assert repr(component) == "eta[1]"


def test_getitem_returns_callable_component_handle():
    t = sp.Symbol("t")
    eta = NoiseField("eta", vector=True, dimension=2)
    assert eta[0](t).expr == sp.Function("eta")(0, t)


def test_scalar_noise_cannot_be_indexed_or_component_accessed():
    xi = NoiseField("xi")
    with pytest.raises(TypeError, match="Indexing"):
        _ = xi[0]
    with pytest.raises(TypeError, match="component"):
        xi.component(0, sp.Symbol("t"))


def test_components_returns_symbolic_vector_with_metadata():
    k, t = sp.symbols("k t")
    values = NoiseField("eta", vector=True, dimension=3).components(k, t)
    assert isinstance(values, SymbolicVector)
    assert values.shape == (3, 1)
    assert values.name == "eta"
    assert values.expr == sp.Matrix([sp.Function("eta")(i, k, t) for i in range(3)])
    assert values.variables == (k, t)


def test_components_requires_vector_and_finite_dimension():
    with pytest.raises(TypeError, match="only available"):
        NoiseField("xi").components()
    with pytest.raises(ValueError, match="Set dimension"):
        NoiseField("eta", vector=True).components()


def test_scalar_mean_is_wrapped():
    mu = sp.Symbol("mu")
    xi = NoiseField("xi", mean=mu)
    assert isinstance(xi.mean, SymbolicExpression)
    assert xi.mean.expr == mu
    assert xi.mean.name == "Mean of xi"


def test_vector_mean_is_wrapped_and_dimension_checked():
    mu0, mu1 = sp.symbols("mu0 mu1")
    eta = NoiseField("eta", vector=True, dimension=2, mean=[mu0, mu1])
    assert isinstance(eta.mean, SymbolicVector)
    assert eta.mean.expr == sp.Matrix([mu0, mu1])
    with pytest.raises(ValueError, match="dimension"):
        NoiseField("bad_eta", vector=True, dimension=3, mean=[mu0, mu1])


def test_scalar_mean_rejects_matrix_input():
    with pytest.raises(TypeError):
        NoiseField("xi", mean=sp.Matrix([1, 2]))


def test_vector_mean_rejects_scalar_input():
    with pytest.raises(TypeError):
        NoiseField("eta", vector=True, mean=sp.Symbol("mu"))


def test_covariance_constructor_argument_establishes_reciprocal_association():
    eta = NoiseField("eta", vector=True, dimension=2)
    covariance = NoiseCovariance(sp.eye(2))
    assert eta.set_covariance(covariance) is eta
    assert eta.covariance is covariance
    assert covariance.noise is eta


def test_covariance_association_can_be_started_from_covariance():
    eta = NoiseField("eta", vector=True, dimension=2)
    covariance = NoiseCovariance(sp.eye(2), noise=eta)
    assert covariance.noise is eta
    assert eta.covariance is covariance


def test_set_covariance_rejects_none():
    with pytest.raises(TypeError, match="cannot be None"):
        NoiseField("xi").set_covariance(None)


def test_display_reports_geometry_mean_and_covariance(capsys):
    eta = NoiseField("eta", vector=True, dimension=2, mean=[0, 1])
    assert eta.display() is eta
    output = capsys.readouterr().out
    assert "Noise field: eta" in output
    assert "Type: vector" in output
    assert "Dimension: 2" in output
    assert "Mean:" in output
    assert "Covariance: unspecified" in output
