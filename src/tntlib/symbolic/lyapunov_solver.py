"""
lyapunov_solver.py
==================

Symbolic solver for the continuous Lyapunov equation

    M C + C M.H + D = 0.

The solver offers an unrestricted linear solve (``method="general"``) and
a user-supplied covariance ansatz (``method="ansatz"``). No ansatz is ever
selected automatically.
"""

from __future__ import annotations

import sympy as sp

from .expressions import SymbolicMatrix, unwrap
from .dynamical_matrix import DynamicalMatrix
from .noise_covariance import NoiseCovariance
from .correlation_matrix import CorrelationMatrix


def _vec_col(matrix):
    """Column-major vectorization of a SymPy matrix."""
    return sp.Matrix(
        [matrix[i, j] for j in range(matrix.cols) for i in range(matrix.rows)]
    )


def _unvec_col(vector, n):
    """Inverse of :func:`_vec_col` for an ``n x n`` matrix."""
    return sp.Matrix(n, n, lambda i, j: vector[j * n + i])


def _ordered_union(*groups):
    """Merge symbol sequences while preserving first occurrence."""
    result = []
    for group in groups:
        for symbol in group:
            if symbol not in result:
                result.append(symbol)
    return tuple(result)


class LyapunovSolver:
    r"""Solve the continuous-time Lyapunov equation

    .. math::

        M C + C M^\dagger + D = 0.

    Parameters
    ----------
    M : DynamicalMatrix, SymbolicMatrix or matrix-like
        Square dynamical matrix.
    D : NoiseCovariance, SymbolicMatrix or matrix-like
        Square noise covariance matrix with the same shape as ``M``.
    method : {"general", "ansatz"}, default="general"
        ``"general"`` solves for all ``n**2`` entries of ``C`` without
        imposing a structural ansatz. ``"ansatz"`` solves using the
        covariance matrix supplied through ``ansatz=``.
    ansatz : matrix-like, optional
        A SymPy-compatible ``n x n`` matrix containing the unknown symbols
        to solve for. Required when ``method="ansatz"``. Symbols already
        present in ``M`` or ``D`` are treated as parameters, not unknowns.
    unknowns : iterable of SymPy symbols, optional
        Explicit list of ansatz unknowns. Normally inferred as the free
        symbols in the ansatz that do not occur in ``M`` or ``D``. Supply
        this when that inference is ambiguous.

    Notes
    -----
    The ansatz is always supplied by the caller. For example::

        a, b, c = sp.symbols("a b c", real=True)
        C_ansatz = [[a, b], [b, c]]
        solver = LyapunovSolver(M, D, method="ansatz", ansatz=C_ansatz)

    The general method vectorizes the equation in column-major order and
    solves the resulting ``n**2 x n**2`` linear system. Stability is not
    imposed or checked.
    """

    _METHODS = {"general", "ansatz"}

    def __init__(self, M, D, method="general", *, ansatz=None, unknowns=None):
        if method not in self._METHODS:
            raise ValueError(
                f"method must be one of {sorted(self._METHODS)}; "
                f"received {method!r}."
            )

        self.M = self._normalize_matrix(M, DynamicalMatrix, "M")
        self.D = self._normalize_matrix(D, NoiseCovariance, "D")

        if self.M.shape != self.D.shape:
            raise ValueError(
                "DynamicalMatrix and NoiseCovariance must have identical "
                f"dimensions; received {self.M.shape} and {self.D.shape}."
            )

        self.method = method
        self.ansatz = self._normalize_ansatz(ansatz) if ansatz is not None else None
        self.unknowns = self._normalize_unknowns(unknowns) if unknowns is not None else None

        if self.ansatz is not None and self.ansatz.shape != self.M.shape:
            raise ValueError(
                f"The ansatz must have shape {self.M.shape}; "
                f"received {self.ansatz.shape}."
            )

        self.method_used = None
        self.C = None
        self.solution = None

    @staticmethod
    def _normalize_matrix(value, target_class, label):
        raw = unwrap(value)
        if isinstance(raw, sp.MatrixBase):
            matrix = sp.Matrix(raw)
        else:
            try:
                matrix = sp.Matrix(raw)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"{label} must be convertible to a SymPy matrix.") from exc

        if matrix.rows == 0 or matrix.cols == 0:
            raise ValueError(f"{label} cannot be an empty matrix.")
        if matrix.rows != matrix.cols:
            raise ValueError(f"{label} must be square; received shape {matrix.shape}.")

        variables = getattr(value, "variables", None)
        parameters = getattr(value, "parameters", None)
        name = getattr(value, "name", None)
        return target_class(
            matrix,
            name=name,
            variables=variables,
            parameters=parameters,
        )

    @staticmethod
    def _normalize_ansatz(ansatz):
        raw = unwrap(ansatz)
        try:
            return sp.Matrix(raw)
        except (TypeError, ValueError) as exc:
            raise TypeError("ansatz must be convertible to a SymPy matrix.") from exc

    @staticmethod
    def _normalize_unknowns(unknowns):
        if isinstance(unknowns, sp.Symbol):
            unknowns = (unknowns,)
        else:
            try:
                unknowns = tuple(unknowns)
            except TypeError as exc:
                raise TypeError("unknowns must be an iterable of SymPy symbols.") from exc

        if not unknowns or any(not isinstance(symbol, sp.Symbol) for symbol in unknowns):
            raise TypeError("unknowns must contain one or more SymPy Symbol objects.")
        if len(set(unknowns)) != len(unknowns):
            raise ValueError("unknowns must not contain duplicates.")
        return unknowns

    @property
    def dimension(self):
        """Dimension ``n`` of the dynamical system."""
        return self.M.shape[0]

    def _lyapunov_equation(self, covariance):
        return (
            self.M.expr * covariance
            + covariance * self.M.expr.conjugate().T
            + self.D.expr
        )

    def _solve_ansatz(self, ansatz=None, unknowns=None):
        """Solve the Lyapunov equation using the caller-provided ansatz."""
        covariance = self.ansatz if ansatz is None else self._normalize_ansatz(ansatz)
        if covariance is None:
            raise ValueError("An explicit covariance ansatz must be supplied.")
        if covariance.shape != self.M.shape:
            raise ValueError(
                f"The ansatz must have shape {self.M.shape}; "
                f"received {covariance.shape}."
            )

        selected_unknowns = (
            self.unknowns if unknowns is None
            else self._normalize_unknowns(unknowns)
        )
        if selected_unknowns is None:
            external_symbols = self.M.expr.free_symbols | self.D.expr.free_symbols
            selected_unknowns = tuple(sorted(
                covariance.free_symbols - external_symbols,
                key=lambda symbol: (symbol.name, sp.default_sort_key(symbol)),
            ))

        if not selected_unknowns:
            residual = self._lyapunov_equation(covariance).applyfunc(sp.simplify)
            if any(entry != 0 for entry in residual):
                raise ValueError(
                    "The supplied ansatz contains no unknowns and does not "
                    "satisfy the Lyapunov equation."
                )
            return covariance, {}

        missing = set(selected_unknowns) - covariance.free_symbols
        if missing:
            raise ValueError(
                f"Unknown symbols not present in the ansatz: {sorted(missing, key=str)}."
            )

        equation_matrix = self._lyapunov_equation(covariance)
        equations = list(equation_matrix)
        equations = [sp.together(entry) for entry in equations]

        solutions = sp.solve(
            equations,
            selected_unknowns,
            dict=True,
            simplify=False,
        )

        complete = [
            solution for solution in solutions
            if all(symbol in solution for symbol in selected_unknowns)
        ]
        if len(complete) != 1:
            raise ValueError(
                "The supplied ansatz did not produce exactly one unique "
                "solution for all requested unknowns. "
                f"Found {len(complete)} complete solution(s)."
            )

        solution = complete[0]
        solved_covariance = covariance.subs(solution, simultaneous=True)
        residual = self._lyapunov_equation(solved_covariance).applyfunc(sp.simplify)
        if any(entry != 0 for entry in residual):
            raise ValueError(
                "The supplied ansatz does not satisfy the full Lyapunov equation."
            )
        return solved_covariance, solution

    def _solve_general(self):
        r"""Solve the unrestricted problem using Kronecker products.

        For column-major vectorization,

        ``vec(M C + C M.H) = [I kron M + conjugate(M) kron I] vec(C)``.
        """
        n = self.dimension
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
        except (
            ValueError,
            ZeroDivisionError,
            sp.matrices.exceptions.NonInvertibleMatrixError,
        ) as exc:
            raise ValueError(
                "The general Lyapunov system could not be solved uniquely. "
                "The Lyapunov operator may be singular for the supplied "
                "dynamical matrix."
            ) from exc

        return _unvec_col(covariance_vector, n)

    def solve(self, simplify=False, *, ansatz=None, unknowns=None):
        """Solve and return the stationary ``CorrelationMatrix``.

        ``ansatz`` and ``unknowns`` may be supplied here or in the constructor.
        Passing them to ``solve`` is useful when reusing a solver instance with
        different user-defined ansätze.
        """
        self.C = None
        self.solution = None
        self.method_used = None

        if self.method == "general":
            if ansatz is not None or unknowns is not None:
                raise ValueError(
                    "ansatz/unknowns are only accepted when method='ansatz'."
                )
            covariance = self._solve_general()
            self.method_used = "general"
        else:
            covariance, self.solution = self._solve_ansatz(
                ansatz=ansatz, unknowns=unknowns
            )
            self.method_used = "ansatz"

        if simplify:
            covariance = covariance.applyfunc(sp.simplify)

        variables = _ordered_union(self.M.variables, self.D.variables)
        parameters = tuple(
            parameter
            for parameter in _ordered_union(self.M.parameters, self.D.parameters)
            if parameter not in variables
        )
        self.C = CorrelationMatrix(
            covariance,
            name="Correlation matrix",
            variables=variables or None,
            parameters=parameters or None,
        )
        return self.C

    def residual(self):
        """Return ``M*C + C*M.H + D`` after a successful solve."""
        if self.C is None:
            raise RuntimeError("Call solve() before residual().")
        return SymbolicMatrix(
            self._lyapunov_equation(self.C.expr),
            name="Lyapunov residual",
            variables=_ordered_union(self.M.variables, self.D.variables, self.C.variables) or None,
            parameters=_ordered_union(self.M.parameters, self.D.parameters, self.C.parameters) or None,
        )

    def verify(self, simplify=True):
        """Return whether the solved covariance satisfies the equation."""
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
