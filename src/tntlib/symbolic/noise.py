"""Scalar and vector-valued symbolic noise fields."""

from __future__ import annotations

import keyword
from numbers import Integral

import sympy as sp

from .expressions import SymbolicExpression, SymbolicVector, unwrap

__all__ = ["Noise"]


class Noise:
    """Represent a scalar or vector-valued symbolic noise field.

    Parameters
    ----------
    name : str, default ``"xi"``
        Valid identifier used as the name of the SymPy field function.
    vector : bool, default False
        If True, the field has a component index as its first argument.
    dimension : int, optional
        Number of components for a vector field. If supplied, integer
        component indices are checked against this dimension.
    mean : scalar/vector-like, optional
        Optional symbolic mean. It is wrapped as ``SymbolicExpression`` or
        ``SymbolicVector`` according to the field type.

    Notes
    -----
    Component indices are zero-based. Symbolic indices are allowed because
    their value may only become known after later substitution. If a
    dimension is specified, literal integer indices are bounds-checked.
    """

    def __init__(self, name="xi", vector=False, dimension=None, mean=None):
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
        self.function = sp.Function(self.name)
        self.mean = None if mean is None else self._wrap_mean(mean)

    def _wrap_mean(self, mean):
        """Wrap and validate the optional field mean."""
        raw = unwrap(mean)

        if self.vector:
            wrapped = SymbolicVector(raw, name=f"Mean of {self.name}")
            if self.dimension is not None and wrapped.size != self.dimension:
                raise ValueError(
                    "The mean vector dimension does not match the noise field."
                )
            return wrapped

        return SymbolicExpression(raw, name=f"Mean of {self.name}")

    def __call__(self, *args):
        """Construct a field value; vector fields take component index first."""
        if self.vector:
            if not args:
                raise ValueError(
                    "A vector noise field requires a component index."
                )
            self._validate_component(args[0])

        return self.function(
            *[sp.sympify(unwrap(arg)) for arg in args]
        )

    def _validate_component(self, component):
        """Validate a vector component index when it can be evaluated."""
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

    def component(self, index, *args):
        """Return one vector-field component as a SymPy field expression."""
        if not self.vector:
            raise TypeError(
                "component() is only available for vector noise fields."
            )
        return self(index, *args)

    def components(self, *args):
        """Return all components as a ``SymbolicVector``.

        A finite ``dimension`` must have been supplied at construction.
        """
        if not self.vector:
            raise TypeError(
                "components() is only available for vector noise fields."
            )
        if self.dimension is None:
            raise ValueError(
                "Set dimension to construct all vector components."
            )

        return SymbolicVector(
            [self.component(i, *args) for i in range(self.dimension)],
            name=self.name,
        )

    def display(self):
        """Print a concise description and return this noise field."""
        field_type = "vector" if self.vector else "scalar"
        print(f"Noise field: {self.name}")
        print(f"Type: {field_type}")
        if self.vector:
            dimension = (
                self.dimension if self.dimension is not None else "unspecified"
            )
            print(f"Dimension: {dimension}")
        mean = self.mean.expr if self.mean is not None else "unspecified"
        print(f"Mean: {mean}")
        return self

    def __repr__(self):
        kind = "vector" if self.vector else "scalar"
        return (
            f"Noise(name={self.name!r}, kind={kind!r}, "
            f"dimension={self.dimension!r})"
        )
