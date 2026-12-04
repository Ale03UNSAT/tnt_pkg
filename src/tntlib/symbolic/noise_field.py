"""Scalar and vector-valued symbolic noise fields.

A NoiseField describes an unknown stochastic field. It is not itself
substituted or evaluated: calls create symbolic scalar/vector fields whose
SymPy function atoms retain a reference to the originating NoiseField. The
Wick engine can use that identity to locate the corresponding covariance.
"""

from __future__ import annotations

import keyword
from numbers import Integral

import sympy as sp

from .expressions import (SymbolicExpression, SymbolicScalar, SymbolicVector, unwrap, _ordered_free_symbols)


class _NoiseComponent:
    """Callable handle for one component of a vector-valued NoiseField."""

    def __init__(self, noise, index):
        self.noise = noise
        self.index = index

    def __call__(self, *arguments, variables=None, parameters=None):
        return self.noise._component_value(
            self.index, *arguments, variables=variables, parameters=parameters
        )

    def __repr__(self):
        return f"{self.noise.name}[{self.index}]"


class NoiseField:
    """Represent an unknown scalar- or vector-valued stochastic field.

    Parameters
    ----------
    name : str, default "xi"
        Identifier used when printing the underlying SymPy function.
    vector : bool, default False
        Whether the noise has a component index.
    dimension : int, optional
        Number of vector components. Required by ``components()`` and used
        to validate numeric component indices.
    mean : scalar/vector-like, optional
        Optional explicitly known mean. If omitted, no zero-mean assumption
        is imposed by this class.
    covariance : object, optional
        Optional covariance object associated with this noise. The covariance
        object is deliberately not evaluated here; the Wick engine consumes it.

    Notes
    -----
    A NoiseField is a symbolic source, not a substitutable field expression.
    Calls return SymbolicScalar or SymbolicVector objects. The SymPy function
    name identifies the noise source; use distinct names for statistically
    distinct sources so the Wick engine can distinguish them.
    """

    def __init__(
        self, name="xi", vector=False, dimension=None, mean=None, covariance=None
    ):
        if not isinstance(name, str):
            raise TypeError("name must be a string.")
        if not name or not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError(
                "name must be a non-empty valid identifier for a SymPy function."
            )
        if not isinstance(vector, bool):
            raise TypeError("vector must be a boolean.")

        if dimension is not None:
            if not vector:
                raise ValueError(
                    "dimension is only meaningful for vector noise fields."
                )
            if (
                not isinstance(dimension, Integral)
                or isinstance(dimension, bool)
                or dimension < 1
            ):
                raise ValueError("dimension must be a positive integer.")
            dimension = int(dimension)

        self.name = name
        self.vector = vector
        self.dimension = dimension
        self.mean = None if mean is None else self._wrap_mean(mean)
        self.covariance = None
        if covariance is not None:
            self.set_covariance(covariance)

        # SymPy's Function factory creates a proper AppliedUndef function,
        # which remains detectable by the symbolic algebra and Wick engine.
        # The function name is the symbolic identity of a noise source:
        # use distinct names for statistically distinct sources.
        self.function = sp.Function(name)
        self.function._noise_field = self

    def _wrap_mean(self, mean):
        raw = unwrap(mean)
        if self.vector:
            wrapped = SymbolicVector(raw, name=f"Mean of {self.name}")
            if self.dimension is not None and wrapped.size != self.dimension:
                raise ValueError(
                    "The mean vector dimension does not match the noise field."
                )
            return wrapped
        return SymbolicExpression(raw, name=f"Mean of {self.name}")

    @staticmethod
    def _metadata(arguments, variables=None, parameters=None):
        """Infer variables from all free symbols in the supplied arguments.

        This also handles composite arguments such as ``t - s``. Explicit
        variables/parameters always take precedence over inference.
        """
        if variables is None:
            variables = _ordered_free_symbols(arguments)
        return variables, parameters

    def _validate_component(self, component):
        if isinstance(component, bool):
            raise TypeError("A boolean is not a valid noise component index.")
        component = sp.sympify(unwrap(component))
        if component.is_integer is False or (
            component.is_number and component.is_integer is not True
        ):
            raise ValueError("A noise component index must be an integer.")
        if (
            self.dimension is not None
            and component.is_Integer
            and not 0 <= int(component) < self.dimension
        ):
            raise IndexError(
                f"Noise component {component} is outside "
                f"[0, {self.dimension - 1}]."
            )
        return component

    def _component_value(
        self, component, *arguments, variables=None, parameters=None
    ):
        component = self._validate_component(component)
        arguments = tuple(sp.sympify(unwrap(arg)) for arg in arguments)
        variables, parameters = self._metadata(
            arguments, variables=variables, parameters=parameters
        )
        expression = self.function(component, *arguments)
        return SymbolicScalar(
            expression,
            name=f"{self.name}_{component}",
            variables=variables,
            parameters=parameters,
        )

    def __call__(self, *arguments, variables=None, parameters=None):
        """Create a symbolic value of this noise field.

        Scalar noise:
            ``eta(k, t)`` -> SymbolicScalar

        Vector noise:
            ``xi(i, k, t)`` -> SymbolicScalar component

        To obtain the complete vector use ``xi.components(k, t)``.
        """
        if self.vector:
            if not arguments:
                raise ValueError("A vector noise field requires a component index.")
            return self._component_value(
                arguments[0],
                *arguments[1:],
                variables=variables,
                parameters=parameters,
            )

        arguments = tuple(sp.sympify(unwrap(arg)) for arg in arguments)
        variables, parameters = self._metadata(
            arguments, variables=variables, parameters=parameters
        )
        return SymbolicScalar(
            self.function(*arguments),
            name=self.name,
            variables=variables,
            parameters=parameters,
        )

    def component(self, index, *arguments, variables=None, parameters=None):
        """Access a vector component.

        With no field arguments, returns a callable component handle, so both
        ``xi.component(0)(k, t)`` and ``xi[0](k, t)`` are supported.
        Supplying field arguments evaluates the component symbolically.
        """
        if not self.vector:
            raise TypeError("component() is only available for vector noise fields.")
        index = self._validate_component(index)
        if arguments:
            return self._component_value(
                index, *arguments, variables=variables, parameters=parameters
            )
        return _NoiseComponent(self, index)

    def __getitem__(self, index):
        if not self.vector:
            raise TypeError("Indexing is only available for vector noise fields.")
        return self.component(index)

    def components(self, *arguments, variables=None, parameters=None):
        """Return all components as one SymbolicVector."""
        if not self.vector:
            raise TypeError("components() is only available for vector noise fields.")
        if self.dimension is None:
            raise ValueError("Set dimension to construct all vector components.")

        arguments = tuple(sp.sympify(unwrap(arg)) for arg in arguments)
        variables, parameters = self._metadata(
            arguments, variables=variables, parameters=parameters
        )
        return SymbolicVector(
            [
                self.function(sp.Integer(i), *arguments)
                for i in range(self.dimension)
            ],
            name=self.name,
            variables=variables,
            parameters=parameters,
        )

    def set_covariance(self, covariance):
        """Associate a covariance object with this noise source.

        If the covariance exposes ``set_noise``, establish the reciprocal
        association as well.
        """
        if covariance is None:
            raise TypeError("covariance cannot be None.")
        self.covariance = covariance
        set_noise = getattr(covariance, "set_noise", None)
        if callable(set_noise) and getattr(covariance, "noise", None) is not self:
            set_noise(self)
        return self

    def display(self):
        """Print the noise-field definition and its associated statistics."""
        from .expressions import _vector_pretty

        field_type = "vector" if self.vector else "scalar"
        print(f"Noise field: {self.name}")
        print(f"Type: {field_type}")
        if self.vector:
            dimension = self.dimension if self.dimension is not None else "unspecified"
            print(f"Dimension: {dimension}")

        if self.mean is None:
            mean = "unspecified"
        elif isinstance(self.mean, SymbolicVector):
            mean = _vector_pretty(self.mean.expr)
        else:
            mean = sp.pretty(self.mean.expr, use_unicode=True)
        print(f"Mean: {mean}")

        if self.covariance is None:
            covariance = "unspecified"
        elif hasattr(self.covariance, "expr"):
            covariance = sp.pretty(self.covariance.expr, use_unicode=True)
        else:
            covariance = sp.pretty(unwrap(self.covariance), use_unicode=True)
        print(f"Covariance: {covariance}")
        return self

    def __repr__(self):
        kind = "vector" if self.vector else "scalar"
        return (
            f"NoiseField(name={self.name!r}, kind={kind!r}, "
            f"dimension={self.dimension!r})"
        )
