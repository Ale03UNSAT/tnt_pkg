"""Comprehensive tests for the Noise symbolic field class.

Run from the project root, adjusting the import path if the package layout
differs:
    pytest -v tests/tests_symbolic/tests_noise.py
"""

import pytest
import sympy as sp

from tntlib.symbolic.noise import Noise
from tntlib.symbolic.expressions import SymbolicExpression, SymbolicVector


# -----------------------------------------------------------------------------
# Construction and representation
# -----------------------------------------------------------------------------

def test_default_scalar_noise():
    noise = Noise()

    assert noise.name == "xi"
    assert noise.vector is False
    assert noise.dimension is None
    assert noise.mean is None
    assert noise.function(sp.Symbol("t")) == sp.Function("xi")(sp.Symbol("t"))


def test_custom_scalar_noise():
    noise = Noise("zeta")

    assert noise.name == "zeta"
    assert noise.vector is False
    assert noise.dimension is None


def test_vector_noise_with_dimension():
    noise = Noise("eta", vector=True, dimension=3)

    assert noise.name == "eta"
    assert noise.vector is True
    assert noise.dimension == 3


def test_vector_noise_without_dimension():
    noise = Noise("eta", vector=True)

    assert noise.vector is True
    assert noise.dimension is None


def test_repr_scalar():
    assert repr(Noise("xi")) == (
        "Noise(name='xi', kind='scalar', dimension=None)"
    )


def test_repr_vector():
    assert repr(Noise("eta", vector=True, dimension=2)) == (
        "Noise(name='eta', kind='vector', dimension=2)"
    )


@pytest.mark.parametrize("name", ["", "not a name", "x-y", "1xi", "class"])
def test_rejects_invalid_function_names(name):
    with pytest.raises(ValueError, match="valid identifier"):
        Noise(name)


def test_rejects_non_string_name():
    with pytest.raises(TypeError, match="name must be a string"):
        Noise(sp.Symbol("xi"))


def test_accepts_unicode_identifier():
    noise = Noise("ξ")
    t = sp.Symbol("t")

    assert noise(t) == sp.Function("ξ")(t)


def test_vector_argument_must_be_boolean():
    with pytest.raises(TypeError, match="vector must be a boolean"):
        Noise("eta", vector=1)


def test_dimension_is_only_valid_for_vector_noise():
    with pytest.raises(ValueError, match="only meaningful"):
        Noise("xi", dimension=2)


@pytest.mark.parametrize("dimension", [0, -1, 1.5, True, "3"])
def test_rejects_invalid_dimensions(dimension):
    with pytest.raises(ValueError, match="positive integer"):
        Noise("eta", vector=True, dimension=dimension)


def test_accepts_positive_integer_dimension():
    # Python's bool is excluded separately; ordinary integer dimensions work.
    noise = Noise("eta", vector=True, dimension=3)
    assert noise.dimension == 3


# -----------------------------------------------------------------------------
# Scalar field evaluation
# -----------------------------------------------------------------------------

def test_scalar_call_with_one_argument():
    t = sp.Symbol("t")
    noise = Noise("xi")

    assert noise(t) == sp.Function("xi")(t)


def test_scalar_call_with_multiple_arguments():
    t, x = sp.symbols("t x")
    noise = Noise("xi")

    assert noise(t, x) == sp.Function("xi")(t, x)


def test_scalar_call_without_arguments():
    noise = Noise("xi")

    assert noise() == sp.Function("xi")()


def test_scalar_call_unwraps_symbolic_expression_arguments():
    t = sp.Symbol("t")
    wrapped_t = SymbolicExpression(t, name="time")
    noise = Noise("xi")

    assert noise(wrapped_t) == sp.Function("xi")(t)


def test_scalar_call_sympifies_python_arguments():
    noise = Noise("xi")

    assert noise(2) == sp.Function("xi")(sp.Integer(2))


# -----------------------------------------------------------------------------
# Vector field evaluation and component handling
# -----------------------------------------------------------------------------

def test_vector_call_requires_component_index():
    noise = Noise("eta", vector=True)

    with pytest.raises(ValueError, match="requires a component index"):
        noise()


def test_vector_call_uses_component_as_first_argument():
    t = sp.Symbol("t")
    noise = Noise("eta", vector=True, dimension=3)

    assert noise(1, t) == sp.Function("eta")(1, t)


@pytest.mark.parametrize("index", [-1, 3, 10])
def test_vector_call_rejects_out_of_range_component(index):
    noise = Noise("eta", vector=True, dimension=3)

    with pytest.raises(IndexError, match="outside"):
        noise(index, sp.Symbol("t"))


@pytest.mark.parametrize("index", [sp.Rational(1, 2), sp.sqrt(2)])
def test_vector_call_rejects_non_integer_numeric_component(index):
    noise = Noise("eta", vector=True, dimension=3)

    with pytest.raises(ValueError, match="must be an integer"):
        noise(index, sp.Symbol("t"))


def test_vector_call_rejects_boolean_component():
    noise = Noise("eta", vector=True, dimension=3)

    with pytest.raises(TypeError, match="boolean"):
        noise(True, sp.Symbol("t"))


def test_symbolic_component_declared_non_integer_is_rejected():
    k = sp.Symbol("k", integer=False)
    noise = Noise("eta", vector=True, dimension=3)

    with pytest.raises(ValueError, match="must be an integer"):
        noise(k, sp.Symbol("t"))


def test_symbolic_component_index_is_allowed():
    k = sp.Symbol("k", integer=True)
    t = sp.Symbol("t")
    noise = Noise("eta", vector=True, dimension=3)

    assert noise(k, t) == sp.Function("eta")(k, t)


def test_component_method_matches_call():
    t = sp.Symbol("t")
    noise = Noise("eta", vector=True, dimension=3)

    assert noise.component(2, t) == noise(2, t)


def test_component_method_rejects_scalar_noise():
    noise = Noise("xi")

    with pytest.raises(TypeError, match="only available"):
        noise.component(0, sp.Symbol("t"))


def test_component_method_propagates_index_validation():
    noise = Noise("eta", vector=True, dimension=2)

    with pytest.raises(IndexError):
        noise.component(2, sp.Symbol("t"))


# -----------------------------------------------------------------------------
# Constructing all vector components
# -----------------------------------------------------------------------------

def test_components_returns_symbolic_vector():
    t = sp.Symbol("t")
    noise = Noise("eta", vector=True, dimension=3)

    result = noise.components(t)

    assert isinstance(result, SymbolicVector)
    assert result.name == "eta"
    assert result.size == 3
    assert result.expr == sp.Matrix([
        sp.Function("eta")(0, t),
        sp.Function("eta")(1, t),
        sp.Function("eta")(2, t),
    ])


def test_components_without_additional_arguments():
    noise = Noise("eta", vector=True, dimension=2)

    result = noise.components()

    assert result.expr == sp.Matrix([
        sp.Function("eta")(0),
        sp.Function("eta")(1),
    ])


def test_components_rejects_scalar_noise():
    noise = Noise("xi")

    with pytest.raises(TypeError, match="only available"):
        noise.components(sp.Symbol("t"))


def test_components_requires_finite_dimension():
    noise = Noise("eta", vector=True)

    with pytest.raises(ValueError, match="Set dimension"):
        noise.components(sp.Symbol("t"))


# -----------------------------------------------------------------------------
# Mean handling
# -----------------------------------------------------------------------------

def test_scalar_mean_is_wrapped_as_symbolic_expression():
    mu = sp.Symbol("mu")
    noise = Noise("xi", mean=mu)

    assert isinstance(noise.mean, SymbolicExpression)
    assert noise.mean.expr == mu
    assert noise.mean.name == "Mean of xi"


def test_scalar_mean_accepts_symbolic_expression():
    mu = sp.Symbol("mu")
    wrapped = SymbolicExpression(mu)
    noise = Noise("xi", mean=wrapped)

    assert isinstance(noise.mean, SymbolicExpression)
    assert noise.mean.expr == mu


def test_scalar_mean_rejects_vector_input():
    with pytest.raises(TypeError, match="scalar"):
        Noise("xi", mean=sp.Matrix([1, 2]))


def test_vector_mean_is_wrapped_as_symbolic_vector():
    mu1, mu2, mu3 = sp.symbols("mu1 mu2 mu3")
    noise = Noise("eta", vector=True, dimension=3, mean=[mu1, mu2, mu3])

    assert isinstance(noise.mean, SymbolicVector)
    assert noise.mean.size == 3
    assert noise.mean.expr == sp.Matrix([mu1, mu2, mu3])
    assert noise.mean.name == "Mean of eta"


def test_vector_mean_accepts_row_matrix_and_converts_to_column():
    mu1, mu2 = sp.symbols("mu1 mu2")
    noise = Noise(
        "eta",
        vector=True,
        dimension=2,
        mean=sp.Matrix([[mu1, mu2]]),
    )

    assert noise.mean.expr == sp.Matrix([mu1, mu2])


def test_vector_mean_dimension_mismatch_is_rejected():
    with pytest.raises(ValueError, match="dimension does not match"):
        Noise("eta", vector=True, dimension=3, mean=[1, 2])


def test_vector_mean_requires_vector_like_input():
    with pytest.raises(TypeError, match="requires an iterable"):
        Noise("eta", vector=True, dimension=2, mean=sp.Symbol("mu"))


def test_vector_mean_rejects_non_vector_matrix():
    with pytest.raises(ValueError, match="one-dimensional"):
        Noise(
            "eta",
            vector=True,
            dimension=4,
            mean=sp.Matrix([[1, 2], [3, 4]]),
        )


def test_vector_mean_without_declared_dimension_is_allowed():
    noise = Noise("eta", vector=True, mean=[1, 2])

    assert isinstance(noise.mean, SymbolicVector)
    assert noise.mean.size == 2


# -----------------------------------------------------------------------------
# Display
# -----------------------------------------------------------------------------

def test_display_scalar_noise(capsys):
    noise = Noise("xi", mean=sp.Symbol("mu"))

    returned = noise.display()
    output = capsys.readouterr().out

    assert returned is noise
    assert "Noise field: xi" in output
    assert "Type: scalar" in output
    assert "Mean: mu" in output


def test_display_vector_noise(capsys):
    noise = Noise("eta", vector=True, dimension=2, mean=[0, 0])

    returned = noise.display()
    output = capsys.readouterr().out

    assert returned is noise
    assert "Noise field: eta" in output
    assert "Type: vector" in output
    assert "Dimension: 2" in output
    assert "Mean:" in output


def test_display_unspecified_vector_dimension(capsys):
    noise = Noise("eta", vector=True)

    noise.display()
    output = capsys.readouterr().out

    assert "Dimension: unspecified" in output
    assert "Mean: unspecified" in output
