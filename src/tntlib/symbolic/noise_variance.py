"""Symbolic noise-variance and noise-covariance matrices."""

from __future__ import annotations

import sympy as sp

from .expressions import SymbolicMatrix, unwrap


class NoiseVariance(SymbolicMatrix):
    r"""Square symbolic noise covariance matrix.

    The matrix conventionally represents second moments of a noise field,
    for example ``<xi(t) xi(t')^dagger> = D delta(t-t')``.

    Parameters
    ----------
    expression : sympy matrix-like or SymbolicMatrix
        Matrix of noise variances/covariances.
    name : str, optional
        Display name. Defaults to ``"Noise covariance"``.
    variables : Symbol or iterable, optional
        Independent variables appearing in the matrix.
    parameters : Symbol or iterable, optional
        Parameters appearing in the matrix.

    Notes
    -----
    The constructor enforces a non-empty square shape but does not force
    Hermiticity or positive semidefiniteness. Such properties can depend on
    assumptions on symbolic parameters and are exposed as diagnostics.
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
            raise ValueError("A NoiseVariance matrix cannot be empty.")

        if matrix.rows != matrix.cols:
            raise ValueError(
                "NoiseVariance must be square; "
                f"received shape {matrix.shape}."
            )

        super().__init__(
            matrix,
            name="Noise covariance" if name is None else name,
            variables=variables,
            parameters=parameters,
        )

    def _new(self, expression):
        return NoiseVariance(
            expression,
            name=self.name,
            **self._metadata_kwargs(expression),
        )

    @property
    def dimension(self) -> int:
        """Number of noise components described by the covariance matrix."""
        return self.expr.rows

    @property
    def is_hermitian(self):
        """Return SymPy's Hermiticity assessment (True, False, or None)."""
        return self.expr.is_hermitian

    def check_hermitian(self, simplify=True):
        """Check Hermiticity, returning ``True``, ``False`` or ``None``.

        ``None`` means SymPy cannot decide from the available assumptions.
        """
        difference = self.expr - self.expr.conjugate().T

        if simplify:
            difference = difference.applyfunc(sp.simplify)

        if difference == sp.zeros(*self.shape):
            return True

        if any(entry.is_zero is False for entry in difference):
            return False

        return None

    @property
    def is_positive_semidefinite(self):
        """Return SymPy's positive-semidefiniteness assessment.

        The result is ``True``, ``False`` or ``None`` when the symbolic
        assumptions are insufficient to decide.
        """
        return self.expr.is_positive_semidefinite
