"""Symbolic correlation matrices."""

from __future__ import annotations

import sympy as sp

from .expressions import (
    SymbolicExpression,
    SymbolicMatrix,
    SymbolicScalar,
    unwrap,
)

class CorrelationMatrix(SymbolicMatrix):
    """Square symbolic matrix of pair correlations.

    The matrix can contain abstract correlation functions or explicit
    expressions. Hermiticity and positive-semidefiniteness are not imposed
    automatically because they depend on the precise correlation definition
    and on assumptions about the entries.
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
        super().__init__(
            expression,
            name="Correlation matrix" if name is None and not isinstance(expression, str)
                 else name,
            variables=variables,
            parameters=parameters,
            rows=rows,
            cols=cols,
            entries=entries,
        )

        if self.expr.rows == 0 or self.expr.cols == 0:
            raise ValueError("A CorrelationMatrix cannot be empty.")
        if self.expr.rows != self.expr.cols:
            raise ValueError(
                "A CorrelationMatrix must be square; "
                f"received shape {self.expr.shape}."
            )

    def _new(self, expression, other=None):
        metadata = self._metadata_kwargs(expression, other)
        return CorrelationMatrix(expression, name=self.name, **metadata)

    @property
    def dimension(self) -> int:
        """Number of components whose correlations are represented."""
        return self.expr.rows

    def structure_factor(self, i, j=None, name=None):
        """Return one correlation entry as a scalar field or expression.

        If ``j`` is omitted, the diagonal entry ``(i, i)`` is returned.
        Abstract function entries remain ``SymbolicScalar`` objects; explicit
        entries are returned as ``SymbolicExpression`` objects.
        """
        if j is None:
            j = i

        expression = self.expr[i, j]
        scalar_name = (
            f"Structure factor ({i}, {j})" if name is None else name
        )
        metadata = {
            "variables": self.variables,
            "parameters": self.parameters,
        }

        if expression.atoms(sp.core.function.AppliedUndef):
            return SymbolicScalar(expression, name=scalar_name, **metadata)
        return SymbolicExpression(expression, name=scalar_name, **metadata)
