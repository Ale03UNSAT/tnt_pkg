
"""Symbolic dynamical matrices.

This module defines :class:`DynamicalMatrix`, a physics-specific wrapper
around :class:`~tntlib.symbolic.expressions.SymbolicMatrix`.
It contains no solver implementation.
"""

from __future__ import annotations

import sympy as sp

from .expressions import SymbolicMatrix, unwrap


class DynamicalMatrix(SymbolicMatrix):
    """Square symbolic matrix describing the linear dynamics of a system.

    Parameters
    ----------
    expression : sympy matrix-like or SymbolicMatrix
        Matrix representing the dynamical operator.
    name : str, optional
        Display name. Defaults to ``"Dynamical matrix"``.
    variables : Symbol or iterable, optional
        Independent variables used in the matrix.
    parameters : Symbol or iterable, optional
        Parameters appearing in the matrix.

    Notes
    -----
    The class validates that the matrix is non-empty and square.
    It does not impose stability, reality, or diagonalizability
    constraints. Those belong to the relevant analysis or solver.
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
            raise ValueError("A DynamicalMatrix cannot be empty.")

        if matrix.rows != matrix.cols:
            raise ValueError(
                "A DynamicalMatrix must be square; "
                f"received shape {matrix.shape}."
            )

        super().__init__(
            matrix,
            name="Dynamical matrix" if name is None else name,
            variables=variables,
            parameters=parameters,
        )

    def _new(self, expression):
        return DynamicalMatrix(
            expression,
            name=self.name,
            **self._metadata_kwargs(expression),
        )

    @property
    def dimension(self) -> int:
        """Number of dynamical variables represented by the matrix."""
        return self.expr.rows
