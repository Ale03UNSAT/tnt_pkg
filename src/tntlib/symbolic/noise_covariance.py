"""Symbolic noise-covariance matrices."""

from __future__ import annotations

import sympy as sp

from .expressions import SymbolicMatrix

class NoiseCovariance(SymbolicMatrix):
    r"""Square symbolic matrix of noise covariances.

    Conventionally, this matrix represents second moments of a noise field,
    for example ``<xi(t) xi(t')^dagger> = D delta(t-t')``.

    Hermiticity and positive-semidefiniteness are diagnostics rather than
    constructor constraints: SymPy may be unable to decide them without
    assumptions on the symbolic entries.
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
        noise=None,
    ):
        super().__init__(
            expression,
            name="Noise covariance" if name is None and not isinstance(expression, str)
                 else name,
            variables=variables,
            parameters=parameters,
            rows=rows,
            cols=cols,
            entries=entries,
        )

        if self.expr.rows == 0 or self.expr.cols == 0:
            raise ValueError("A NoiseCovariance matrix cannot be empty.")
        if self.expr.rows != self.expr.cols:
            raise ValueError(
                "A NoiseCovariance matrix must be square; "
                f"received shape {self.expr.shape}."
            )

        self.noise = None
        if noise is not None:
            self.set_noise(noise)

    def set_noise(self, noise):
        """Associate this covariance matrix with its originating NoiseField."""
        from .noise_field import NoiseField

        if not isinstance(noise, NoiseField):
            raise TypeError("noise must be a NoiseField instance.")

        if noise.vector and noise.dimension is not None:
            if self.dimension != noise.dimension:
                raise ValueError(
                    "The covariance dimension must match the noise-field dimension."
                )

        self.noise = noise
        if noise.covariance is not self:
            noise.covariance = self
        return self

    def _new(self, expression, other=None):
        metadata = self._metadata_kwargs(expression, other)
        return NoiseCovariance(
            expression, name=self.name, noise=self.noise, **metadata
        )

    def __call__(self, *arguments):
        """Re-argument the covariance while retaining its NoiseField link."""
        result = super().__call__(*arguments)
        if self.noise is not None:
            result.set_noise(self.noise)
        return result

    @property
    def dimension(self) -> int:
        """Number of noise components described by the covariance matrix."""
        return self.expr.rows

    @property
    def is_hermitian(self):
        """Return SymPy's Hermiticity assessment (True, False, or None)."""
        return self.expr.is_hermitian

    def check_hermitian(self, simplify=True):
        """Check Hermiticity, returning True, False or None.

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
        """Return SymPy's positive-semidefiniteness assessment."""
        return self.expr.is_positive_semidefinite
