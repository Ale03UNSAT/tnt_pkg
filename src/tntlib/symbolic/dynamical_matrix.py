"""Symbolic dynamical matrices."""

from __future__ import annotations

import sympy as sp

from .expressions import SymbolicMatrix, unwrap

class DynamicalMatrix(SymbolicMatrix):
    """Square symbolic matrix describing the linear dynamics of a system.

    It accepts either an existing matrix expression or the field-style
    construction supported by :class:`SymbolicMatrix`.

    Examples
    --------
    Explicit matrix::

        A = DynamicalMatrix([[a, b], [c, d]], variables=(k,))

    Generated abstract matrix::

        A = DynamicalMatrix("A", rows=2, cols=2, variables=(k, t))
    """

    def __init__(
        self,
        expression,
        name=None,
        variables=None,
        parameters=None,
        *,
        rows=None,
        cols=None,
        entries=None,
    ):
        # SymbolicMatrix handles both generated fields and explicit matrices.
        super().__init__(
            expression,
            name="Dynamical matrix" if name is None and not isinstance(expression, str)
                 else name,
            variables=variables,
            parameters=parameters,
            rows=rows,
            cols=cols,
            entries=entries,
        )

        if self.expr.rows == 0 or self.expr.cols == 0:
            raise ValueError("A DynamicalMatrix cannot be empty.")
        if self.expr.rows != self.expr.cols:
            raise ValueError(
                "A DynamicalMatrix must be square; "
                f"received shape {self.expr.shape}."
            )

    def _new(self, expression, other=None):
        metadata = self._metadata_kwargs(expression, other)
        return DynamicalMatrix(expression, name=self.name, **metadata)

    @property
    def dimension(self) -> int:
        """Number of dynamical variables represented by the matrix."""
        return self.expr.rows
