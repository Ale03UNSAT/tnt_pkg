"""Symbolic correlation matrices."""

from __future__ import annotations

import sympy as sp

from .expressions import SymbolicExpression, SymbolicMatrix, unwrap


class CorrelationMatrix(SymbolicMatrix):
    r"""Square symbolic matrix of pair correlations.

    Parameters
    ----------
    expression : sympy matrix-like or SymbolicMatrix
        Matrix containing correlation functions or moments.
    name : str, optional
        Display name. Defaults to ``"Correlation matrix"``.
    variables : Symbol or iterable, optional
        Independent variables appearing in the matrix.
    parameters : Symbol or iterable, optional
        Parameters appearing in the matrix.

    Notes
    -----
    The class validates that the matrix is non-empty and square. It does not
    impose Hermiticity or positive semidefiniteness because these properties
    depend on the precise definition (equal-time, unequal-time, Fourier-space,
    etc.) and on assumptions about the symbolic entries.
    """

    def __init__(
        self,
        expression,
        name=None,
        variables=None,
        parameters=None,
    ):
        matrix = sp.Matrix(unwrap(expression))

        if matrix.rows == 0 or matrix.cols == 0:
            raise ValueError("A CorrelationMatrix cannot be empty.")

        if matrix.rows != matrix.cols:
            raise ValueError(
                "CorrelationMatrix must be square; "
                f"received shape {matrix.shape}."
            )

        super().__init__(
            matrix,
            name="Correlation matrix" if name is None else name,
            variables=variables,
            parameters=parameters,
        )

    def _new(self, expression):
        return CorrelationMatrix(
            expression,
            name=self.name,
            **self._metadata_kwargs(expression),
        )

    @property
    def dimension(self) -> int:
        """Number of components whose correlations are represented."""
        return self.expr.rows

    def structure_factor(self, i, j=None, name=None):
        """Return one matrix entry as a :class:`SymbolicExpression`.

        If ``j`` is omitted, the diagonal entry ``(i, i)`` is returned.
        The returned scalar inherits the variable/parameter classifications
        relevant to that entry.
        """
        if j is None:
            j = i

        expression = self.expr[i, j]
        return SymbolicExpression(
            expression,
            name=(
                f"Structure factor ({i}, {j})"
                if name is None
                else name
            ),
            **self._metadata_kwargs(expression),
        )
