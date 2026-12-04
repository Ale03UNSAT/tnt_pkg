"""
lyapunov_solver.py
==================

Symbolic solver for the continuous Lyapunov equation

    M C + C M.H + D = 0,

where ``M`` is the dynamical matrix, ``D`` is the noise covariance and
``C`` is the stationary correlation matrix.

The general solver supports arbitrary square dimensions.  A restricted
six-variable 3x3 ansatz is retained as an optional special-purpose method.
"""

from __future__ import annotations

import sympy as sp

from .expressions import SymbolicMatrix, unwrap
from .dynamical_matrix import DynamicalMatrix
from .noise_variance import NoiseVariance
from .correlation_matrix import CorrelationMatrix


def _vec_col(matrix):
    """Column-major vectorization of a SymPy matrix."""
    return sp.Matrix(
        [matrix[i, j] for j in range(matrix.cols) for i in range(matrix.rows)]
    )


def _unvec_col(vector, n):
    """Inverse of :func:`_vec_col` for an ``n x n`` matrix."""
    return sp.Matrix(n, n, lambda i, j: vector[j * n + i])


class LyapunovSolver:
    r"""Solve the continuous-time Lyapunov equation.

    The equation solved is

    .. math::

        M C + C M^\dagger + D = 0.

    Parameters
    ----------
    M : DynamicalMatrix, SymbolicMatrix or matrix-like
        Square dynamical matrix.
    D : NoiseVariance, SymbolicMatrix or matrix-like
        Square noise covariance matrix with the same shape as ``M``.
    method : {"auto", "general", "structured"}, default="auto"
        ``"general"`` solves the unrestricted system for any dimension.
        ``"structured"`` uses the restricted six-real-variable 3x3 ansatz
        documented below. ``"auto"`` tries that ansatz for 3x3 systems and
        otherwise uses the general method. If the ansatz is not applicable
        or does not yield a verified unique solution, ``"auto"`` falls back
        to the general method.

    Notes
    -----
    The structured method assumes the specific form

    .. math::

        C = \\begin{pmatrix}
        a & ib & ic \\\\
        -ib & d & h \\\\
        -ic & h & f
        \\end{pmatrix},

    with six real unknowns. This is **not** a general Hermitian ansatz and
    must only be used when the physical problem guarantees this structure.

    The general method vectorizes the equation in column-major order and
    solves the resulting ``n**2 x n**2`` linear system. A unique solution
    exists when the associated Lyapunov operator is nonsingular. For a
    stable continuous-time system, the eigenvalues of ``M`` must have
    strictly negative real parts. Stability is not imposed or checked here.
    """

    _METHODS = {"auto", "general", "structured"}

    def __init__(self, M, D, method="auto"):
        if method not in self._METHODS:
            raise ValueError(
                f"method must be one of {sorted(self._METHODS)}; "
                f"received {method!r}."
            )

        # Normalize all inputs to the physical TNT matrix wrappers.
        self.M = M if isinstance(M, DynamicalMatrix) else DynamicalMatrix(unwrap(M))
        self.D = D if isinstance(D, NoiseVariance) else NoiseVariance(unwrap(D))

        if self.M.shape != self.D.shape:
            raise ValueError(
                "DynamicalMatrix and NoiseVariance must have identical "
                f"dimensions; received {self.M.shape} and {self.D.shape}."
            )

        self.method = method
        self.method_used = None
        self.C = None
        self.solution = None

    @property
    def dimension(self):
        """Dimension ``n`` of the dynamical system."""
        return self.M.shape[0]

    def _solve_structured(self):
        """Solve the special restricted 3x3 covariance ansatz."""
        if self.M.shape != (3, 3):
            raise ValueError(
                "The structured Lyapunov method is available only for 3x3 systems."
            )

        a, b, c, d, h, f = sp.symbols(
            "_lyap_a _lyap_b _lyap_c _lyap_d _lyap_h _lyap_f",
            real=True,
        )
        unknowns = (a, b, c, d, h, f)

        covariance = sp.Matrix([
            [a, sp.I * b, sp.I * c],
            [-sp.I * b, d, h],
            [-sp.I * c, h, f],
        ])

        equation = (
            self.M.expr * covariance
            + covariance * self.M.expr.conjugate().T
            + self.D.expr
        )

        # These six equations correspond to the independent entries
        # under the restricted ansatz. The full residual is checked below.
        equations = [
            sp.re(equation[0, 0]),
            sp.re(equation[0, 1] / sp.I),
            sp.re(equation[0, 2] / sp.I),
            sp.re(equation[1, 1]),
            sp.re(equation[1, 2]),
            sp.re(equation[2, 2]),
        ]

        solutions = sp.solve(
            equations,
            unknowns,
            dict=True,
            simplify=False,
        )

        if len(solutions) != 1 or any(symbol not in solutions[0] for symbol in unknowns):
            raise ValueError(
                "The restricted 3x3 ansatz did not produce one unique "
                "solution for all six unknowns."
            )

        solution = solutions[0]
        covariance = covariance.subs(solution, simultaneous=True)

        residual = (
            self.M.expr * covariance
            + covariance * self.M.expr.conjugate().T
            + self.D.expr
        ).applyfunc(sp.simplify)

        if any(entry != 0 for entry in residual):
            raise ValueError(
                "The restricted 3x3 ansatz does not satisfy the full "
                "Lyapunov equation."
            )

        return covariance, solution

    def _solve_general(self):
        r"""Solve the unrestricted ``n x n`` problem using Kronecker products.

        For column-major vectorization,

            vec(M C + C M.H)
              = [I kron M + conjugate(M) kron I] vec(C).

        Thus the Lyapunov equation becomes a linear system with ``n**2``
        unknowns. This method makes no Hermiticity or sparsity ansatz for C.
        """
        n = self.dimension

        # The Kronecker operator is n**2 by n**2, but its structure is
        # block-sparse: each Kronecker term contains only n copies of the
        # original n x n matrix. Building it as a SparseMatrix avoids
        # allocating a mostly-zero dense n**2 x n**2 array.
        identity = sp.SparseMatrix(sp.eye(n))
        dynamical = sp.SparseMatrix(self.M.expr)
        dynamical_conjugate = sp.SparseMatrix(self.M.expr.conjugate())

        operator = (
            sp.kronecker_product(identity, dynamical)
            + sp.kronecker_product(dynamical_conjugate, identity)
        )
        rhs = -sp.SparseMatrix(_vec_col(self.D.expr))

        try:
            covariance_vector = operator.LUsolve(rhs)
        except (ValueError, ZeroDivisionError, sp.matrices.exceptions.NonInvertibleMatrixError) as exc:
            raise ValueError(
                "The general Lyapunov system could not be solved uniquely. "
                "The Lyapunov operator may be singular for the supplied "
                "dynamical matrix."
            ) from exc

        return _unvec_col(covariance_vector, n)

    def solve(self, simplify=False):
        """Solve the Lyapunov equation and return a ``CorrelationMatrix``.

        Parameters
        ----------
        simplify : bool, default=False
            Apply ``sympy.simplify`` to every entry of the resulting matrix.
            Disabled by default because simplification can be expensive for
            larger symbolic systems.
        """
        self.C = None
        self.solution = None
        self.method_used = None

        if self.method == "general":
            covariance = self._solve_general()
            self.method_used = "general"

        elif self.method == "structured":
            covariance, self.solution = self._solve_structured()
            self.method_used = "structured"

        elif self.method == "auto":
            if self.M.shape == (3, 3):
                try:
                    covariance, self.solution = self._solve_structured()
                    self.method_used = "structured"
                except (
                    ValueError,
                    NotImplementedError,
                    ZeroDivisionError,
                    sp.matrices.exceptions.NonInvertibleMatrixError,
                ):
                    covariance = self._solve_general()
                    self.solution = None
                    self.method_used = "general"
            else:
                covariance = self._solve_general()
                self.method_used = "general"

        if simplify:
            covariance = covariance.applyfunc(sp.simplify)

        self.C = CorrelationMatrix(
            covariance,
            name="Correlation matrix",
        )
        return self.C

    def residual(self):
        """Return the matrix residual ``M*C + C*M.H + D``.

        Raises
        ------
        RuntimeError
            If :meth:`solve` has not been called successfully.
        """
        if self.C is None:
            raise RuntimeError("Call solve() before residual().")

        residual = (
            self.M.expr * self.C.expr
            + self.C.expr * self.M.expr.conjugate().T
            + self.D.expr
        )
        return SymbolicMatrix(residual, name="Lyapunov residual")

    def verify(self, simplify=True):
        """Return whether the solved covariance satisfies the equation.

        ``simplify=True`` simplifies each residual entry before testing it.
        """
        residual = self.residual().expr
        if simplify:
            residual = residual.applyfunc(sp.simplify)
        return all(entry == 0 for entry in residual)

    def display(self):
        """Display the selected method and the solution, if available."""
        print(f"Lyapunov solver: {self.method_used or 'not solved'}")
        if self.C is not None:
            self.C.display()
        return self
