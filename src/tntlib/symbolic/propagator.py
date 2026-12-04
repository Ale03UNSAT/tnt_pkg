"""Symbolic scalar, vector and matrix propagators and their symmetries.

Gaussian moment evaluation is implemented separately in :mod:`wick`.

Argument conventions
--------------------
* scalar: ``G(k, t)``
* vector: ``G(a, k, t)`` (``a`` is the component index)
* matrix: ``G(i, j, k, t)``

Symmetries are never assumed automatically: register only relations that
hold for the physical propagator, using the built-in helpers or a custom
:class:`PropagatorSymmetry`.
"""

from __future__ import annotations

import keyword
from numbers import Integral
from typing import Sequence

import sympy as sp

from .expressions import (
    SymbolicExpression,
    SymbolicVector,
    SymbolicMatrix,
    SymbolicObject,
    unwrap,
)


def _sympify_scalar(value):
    """Convert a scalar-like input to a SymPy scalar expression."""
    value = unwrap(value)
    if isinstance(value, sp.MatrixBase):
        raise TypeError("Expected a scalar expression, received a matrix/vector.")
    result = sp.sympify(value)
    if not isinstance(result, sp.Basic):
        raise TypeError("Expected a scalar SymPy expression.")
    return result


def _rewrap_like(original, result):
    """Preserve the most specific TNT wrapper type after rewriting."""
    if isinstance(original, SymbolicVector):
        return SymbolicVector(result, name=original.name)
    if isinstance(original, SymbolicMatrix):
        return SymbolicMatrix(result, name=original.name)
    if isinstance(original, SymbolicExpression):
        return SymbolicExpression(result, name=original.name)
    if isinstance(original, SymbolicObject):
        if isinstance(result, sp.MatrixBase):
            if result.cols == 1 or result.rows == 1:
                return SymbolicVector(result, name=original.name)
            return SymbolicMatrix(result, name=original.name)
        return SymbolicExpression(result, name=original.name)
    return result


def _validate_name(name):
    if not isinstance(name, str):
        raise TypeError("Propagator name must be a string.")
    if not name or not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError("Propagator name must be a valid non-empty identifier.")
    return name


def _as_argument_tuple(arguments, label):
    if isinstance(arguments, (str, bytes)):
        raise TypeError(f"{label} must be a sequence of symbolic arguments.")
    try:
        return tuple(_sympify_scalar(arg) for arg in arguments)
    except TypeError as exc:
        raise TypeError(f"{label} must be a sequence of symbolic arguments.") from exc


class PropagatorSymmetry:
    """Pattern-based transformation of a propagator call.

    Every ``Symbol`` in ``target_args`` is a pattern variable. Repeated
    pattern symbols must match the same expression. Non-symbol expressions
    are matched structurally. Use ``canonical=True`` for exchange rules
    where the replacement should be selected according to SymPy sort order,
    preventing the reverse exchange from being applied on a later pass.
    """

    def __init__(
        self,
        name: str,
        target_args: Sequence,
        source_args: Sequence,
        factor=1,
        canonical: bool = False,
    ):
        if not isinstance(name, str) or not name:
            raise ValueError("Symmetry name must be a non-empty string.")
        self.name = name
        self.target_args = _as_argument_tuple(target_args, "target_args")
        self.source_args = _as_argument_tuple(source_args, "source_args")
        self.factor = _sympify_scalar(factor)
        if not isinstance(canonical, bool):
            raise TypeError("canonical must be a boolean.")
        self.canonical = canonical

        if len(self.target_args) != len(self.source_args):
            raise ValueError(
                "target_args and source_args must have the same length."
            )

    @staticmethod
    def _match(pattern, value, substitutions):
        pattern = sp.sympify(unwrap(pattern))
        value = sp.sympify(unwrap(value))

        if isinstance(pattern, sp.Symbol):
            if pattern in substitutions:
                return sp.simplify(substitutions[pattern] - value) == 0
            substitutions[pattern] = value
            return True

        if pattern == value:
            return True

        # A compound negative-symbol pattern (for example ``-t``) is
        # represented as an unevaluated multiplication, whereas a negative
        # numeric argument such as ``-3`` is an atomic SymPy number. Handle
        # this narrow case explicitly. Avoid unrestricted algebraic matching:
        # otherwise ``-k`` would incorrectly match ``+k`` by assigning k -> -k.
        pattern_symbols = tuple(pattern.free_symbols)
        if (
            value.is_number
            and value.is_negative is True
            and len(pattern_symbols) == 1
        ):
            coefficient, remainder = pattern.as_coeff_Mul()
            symbol = pattern_symbols[0]
            if remainder == symbol and coefficient.is_negative is True:
                candidate = sp.cancel(value / coefficient)
                if symbol not in substitutions or sp.simplify(
                    substitutions[symbol] - candidate
                ) == 0:
                    substitutions[symbol] = candidate
                    return True

        if pattern.is_Atom or value.is_Atom:
            return False
        if pattern.func != value.func or len(pattern.args) != len(value.args):
            return False

        # Use a private copy so a failed nested match cannot leave partial
        # substitutions behind.
        local = dict(substitutions)
        for pattern_arg, value_arg in zip(pattern.args, value.args):
            if not PropagatorSymmetry._match(pattern_arg, value_arg, local):
                return False
        substitutions.update(local)
        return True

    @staticmethod
    def _sort_key(args):
        return tuple(sp.default_sort_key(arg) for arg in args)

    def apply_with_factor(self, propagator_call):
        """Return ``(factor, transformed_call)`` or ``None`` if unmatched."""
        if not isinstance(propagator_call, sp.Function):
            return None
        if len(propagator_call.args) != len(self.target_args):
            return None

        substitutions = {}
        for pattern, value in zip(self.target_args, propagator_call.args):
            if not self._match(pattern, value, substitutions):
                return None

        new_args = tuple(
            arg.subs(substitutions, simultaneous=True)
            for arg in self.source_args
        )

        if self.canonical and self._sort_key(new_args) >= self._sort_key(
            propagator_call.args
        ):
            return None

        transformed = propagator_call.func(*new_args)
        return self.factor, transformed

    def apply(self, propagator_call):
        """Apply this symmetry, including its multiplicative factor."""
        result = self.apply_with_factor(propagator_call)
        if result is None:
            return None
        factor, transformed_call = result
        return factor * transformed_call

    def __repr__(self):
        return (
            f"PropagatorSymmetry(name={self.name!r}, "
            f"target_args={self.target_args!r}, "
            f"source_args={self.source_args!r}, factor={self.factor!r}, "
            f"canonical={self.canonical!r})"
        )


class Propagator:
    """Define an abstract or explicit scalar-, vector- or matrix propagator.

    Parameters
    ----------
    name : str, default ``"G"``
        Valid identifier used for the SymPy function.
    matrix : bool, default False
        Backward-compatible selector for matrix propagators.
    expression : optional
        Explicit scalar, vector or square-matrix expression.
    momentum, time : optional
        Symbols identifying momentum and time arguments. They enable the
        corresponding built-in symmetry helpers.
    kind : {"scalar", "vector", "matrix"}, optional
        Explicit value type. If omitted, it is inferred from ``expression``
        or defaults to ``"scalar"``.
    vector : bool, default False
        Backward-compatible selector for vector propagators.

    Notes
    -----
    A scalar propagator takes two arguments, a vector propagator three, and
    a matrix propagator four. Symmetries are opt-in: no physical relation is
    silently imposed.
    """

    _KINDS = {"scalar", "vector", "matrix"}

    def __init__(
        self,
        name: str = "G",
        matrix: bool = False,
        expression=None,
        momentum=None,
        time=None,
        *,
        kind=None,
        vector: bool = False,
    ):
        self.name = _validate_name(name)
        if not isinstance(matrix, bool) or not isinstance(vector, bool):
            raise TypeError("matrix and vector selectors must be booleans.")
        if matrix and vector:
            raise ValueError("Choose only one of matrix=True or vector=True.")

        self.momentum = None if momentum is None else _sympify_scalar(momentum)
        self.time = None if time is None else _sympify_scalar(time)
        self.symmetries = []

        if kind is None:
            kind = "matrix" if matrix else ("vector" if vector else None)
        elif matrix or vector:
            raise ValueError(
                "Use either kind= or the legacy matrix/vector selector, not both."
            )

        if kind is not None and (
            not isinstance(kind, str) or kind not in self._KINDS
        ):
            raise ValueError(f"kind must be one of {tuple(sorted(self._KINDS))}.")

        inferred_kind = self._infer_kind(expression) if expression is not None else None
        if kind is None:
            kind = inferred_kind or "scalar"
        elif inferred_kind is not None and inferred_kind != kind:
            raise TypeError(
                f"Propagator kind is {kind!r}, but expression is {inferred_kind!r}."
            )

        self.kind = kind
        self.matrix = kind == "matrix"  # legacy public attribute
        self.vector = kind == "vector"
        self.function = sp.Function(self.name)
        self.expression = (
            None if expression is None else self._validate_expression(expression)
        )

    @staticmethod
    def _infer_kind(expression):
        if isinstance(expression, SymbolicVector):
            return "vector"
        if isinstance(expression, SymbolicMatrix):
            return "matrix"

        raw = unwrap(expression)
        if isinstance(raw, sp.MatrixBase):
            return "vector" if raw.rows == 1 or raw.cols == 1 else "matrix"

        if isinstance(raw, (list, tuple)):
            try:
                matrix = sp.Matrix(raw)
            except (TypeError, ValueError):
                return "scalar"
            return "vector" if matrix.rows == 1 or matrix.cols == 1 else "matrix"

        return "scalar"

    def _validate_expression(self, expression):
        raw = unwrap(expression)

        if self.kind == "scalar":
            return _sympify_scalar(raw)

        if self.kind == "vector":
            vector = SymbolicVector(raw)
            return vector.expr

        if not isinstance(raw, (sp.MatrixBase, list, tuple)):
            raise TypeError(
                "A matrix propagator requires a SymbolicMatrix or matrix-like expression."
            )

        matrix = sp.Matrix(raw)
        if matrix.rows == 0 or matrix.cols == 0:
            raise ValueError("A matrix propagator expression cannot be empty.")
        if matrix.rows != matrix.cols:
            raise ValueError("A matrix propagator expression must be square.")
        return matrix.applyfunc(_sympify_scalar)

    @property
    def nargs(self):
        """Number of arguments used by the abstract propagator function."""
        return {"scalar": 2, "vector": 3, "matrix": 4}[self.kind]

    def __call__(self, *args):
        """Construct an abstract propagator component/call."""
        if len(args) != self.nargs:
            raise ValueError(
                f"{self.kind.capitalize()} propagator {self.name} expects "
                f"{self.nargs} arguments, got {len(args)}."
            )
        return self.function(
            *[_sympify_scalar(arg) for arg in args]
        )

    def element(self, *args):
        """Return an explicit component as a ``SymbolicExpression``.

        Scalar: ``element()``; vector: ``element(i)``; matrix: ``element(i, j)``.
        """
        if self.expression is None:
            raise ValueError(
                f"Propagator {self.name!r} has no explicit expression."
            )

        if self.kind == "scalar":
            if args:
                raise ValueError("A scalar propagator element takes no indices.")
            value = self.expression
        elif self.kind == "vector":
            if len(args) != 1:
                raise ValueError(
                    "A vector propagator element requires element(i)."
                )
            value = self.expression[args[0], 0]
        else:
            if len(args) != 2:
                raise ValueError(
                    "A matrix propagator element requires element(i, j)."
                )
            value = self.expression[args[0], args[1]]

        return SymbolicExpression(value, name=f"{self.name} component")

    def set_expression(self, expression):
        """Set or replace the explicit analytical expression."""
        self.expression = self._validate_expression(expression)
        return self

    def add_symmetry(self, symmetry: PropagatorSymmetry):
        """Register a custom or built-in propagator symmetry."""
        if not isinstance(symmetry, PropagatorSymmetry):
            raise TypeError("symmetry must be a PropagatorSymmetry instance.")
        if len(symmetry.target_args) != self.nargs:
            raise ValueError(
                "The symmetry argument count does not match this propagator."
            )
        self.symmetries.append(symmetry)
        return symmetry

    @staticmethod
    def _validate_sign(sign):
        if sign not in (-1, 1):
            raise ValueError("sign must be +1 or -1.")
        return sign

    def add_momentum_parity(self, sign=1):
        r"""Register ``G(..., -k, t) = sign * G(..., k, t)``."""
        if self.momentum is None:
            raise ValueError("Set momentum when constructing the propagator.")
        self._validate_sign(sign)

        k, t = sp.symbols("_G_k _G_t")
        if self.kind == "scalar":
            target, source = (-k, t), (k, t)
        elif self.kind == "vector":
            a = sp.Symbol("_G_a")
            target, source = (a, -k, t), (a, k, t)
        else:
            i, j = sp.symbols("_G_i _G_j")
            target, source = (i, j, -k, t), (i, j, k, t)

        return self.add_symmetry(
            PropagatorSymmetry("momentum_parity", target, source, sign)
        )

    def add_time_parity(self, sign=1):
        r"""Register ``G(..., k, -t) = sign * G(..., k, t)``."""
        if self.time is None:
            raise ValueError("Set time when constructing the propagator.")
        self._validate_sign(sign)

        k, t = sp.symbols("_G_k _G_t")
        if self.kind == "scalar":
            target, source = (k, -t), (k, t)
        elif self.kind == "vector":
            a = sp.Symbol("_G_a")
            target, source = (a, k, -t), (a, k, t)
        else:
            i, j = sp.symbols("_G_i _G_j")
            target, source = (i, j, k, -t), (i, j, k, t)

        return self.add_symmetry(
            PropagatorSymmetry("time_parity", target, source, sign)
        )

    def add_time_index_exchange(self, sign=1):
        r"""Register ``G(i,j,k,-t) = sign * G(j,i,k,t)``."""
        if self.kind != "matrix":
            raise ValueError("Time/index exchange requires a matrix propagator.")
        if self.time is None:
            raise ValueError("Set time when constructing the propagator.")
        self._validate_sign(sign)

        i, j, k, t = sp.symbols("_G_i _G_j _G_k _G_t")
        return self.add_symmetry(
            PropagatorSymmetry(
                "time_index_exchange",
                (i, j, k, -t),
                (j, i, k, t),
                sign,
            )
        )

    def add_transpose_symmetry(self, sign=1):
        r"""Register ``G(i,j,k,t) = sign * G(j,i,k,t)``."""
        if self.kind != "matrix":
            raise ValueError("Transpose symmetry requires a matrix propagator.")
        self._validate_sign(sign)

        i, j, k, t = sp.symbols("_G_i _G_j _G_k _G_t")
        return self.add_symmetry(
            PropagatorSymmetry(
                "transpose",
                (i, j, k, t),
                (j, i, k, t),
                sign,
                canonical=True,
            )
        )

    def add_default_symmetries(
        self,
        *,
        momentum_parity=None,
        time_parity=None,
        time_index_exchange=None,
        transpose=None,
    ):
        """Register selected built-in symmetry rules in one call.

        Each argument is ``None`` (do not register), ``+1`` (even/symmetric)
        or ``-1`` (odd/antisymmetric). No symmetry is assumed by default.
        """
        options = (
            ("momentum_parity", momentum_parity),
            ("time_parity", time_parity),
            ("time_index_exchange", time_index_exchange),
            ("transpose", transpose),
        )
        for name, sign in options:
            if sign is None:
                continue
            if name == "momentum_parity":
                self.add_momentum_parity(sign)
            elif name == "time_parity":
                self.add_time_parity(sign)
            elif name == "time_index_exchange":
                self.add_time_index_exchange(sign)
            else:
                self.add_transpose_symmetry(sign)
        return self

    def clear_symmetries(self):
        """Remove all registered symmetry rules."""
        self.symmetries.clear()
        return self

    def display(self):
        print(f"Propagator: {self.name}")
        print(f"Type: {self.kind}")
        print(f"Momentum: {self.momentum}")
        print(f"Time: {self.time}")
        print(f"Explicit expression available: {self.expression is not None}")
        print("Registered symmetries:")
        if not self.symmetries:
            print("  (none)")
        else:
            for symmetry in self.symmetries:
                print(f"  - {symmetry}")
        return self

    def __repr__(self):
        return (
            f"Propagator(name={self.name!r}, kind={self.kind!r}, "
            f"expression={'set' if self.expression is not None else None!r}, "
            f"symmetries={len(self.symmetries)})"
        )


class PropagatorSimplifier:
    """Apply registered propagator symmetry rules to symbolic expressions."""

    def __init__(self, propagators=None):
        self.propagators = []
        if propagators is not None:
            if isinstance(propagators, Propagator):
                propagators = [propagators]
            for propagator in propagators:
                self.add_propagator(propagator)

    def add_propagator(self, propagator: Propagator):
        """Register a propagator; reject ambiguous duplicate function names."""
        if not isinstance(propagator, Propagator):
            raise TypeError("Expected a Propagator instance.")

        for existing in self.propagators:
            if existing.function == propagator.function:
                if existing is propagator:
                    return self
                raise ValueError(
                    f"A propagator named {propagator.name!r} is already registered."
                )

        self.propagators.append(propagator)
        return self

    def _rewrite_call(self, atom):
        for propagator in self.propagators:
            if atom.func != propagator.function:
                continue

            current = atom
            total_factor = sp.Integer(1)
            for symmetry in propagator.symmetries:
                replacement = symmetry.apply_with_factor(current)
                if replacement is not None:
                    factor, transformed_call = replacement
                    total_factor *= factor
                    current = transformed_call
            return total_factor * current

        return atom

    def simplify_propagators(self, expression):
        """Apply each registered symmetry at most once to each function call."""
        original = expression
        expression = sp.sympify(unwrap(expression))

        known_functions = {prop.function for prop in self.propagators}
        replacements = {}
        for atom in expression.atoms(sp.Function):
            if atom.func not in known_functions:
                continue
            rewritten = self._rewrite_call(atom)
            # Do not include unchanged outer calls: xreplace treats an exact
            # match as terminal and would otherwise skip rewrites in children.
            if rewritten != atom:
                replacements[atom] = rewritten
        result = expression.xreplace(replacements)
        return _rewrap_like(original, result)

    def simplify(self, expression, algebraic=False, max_passes=5):
        """Rewrite to a fixed point, stopping if a rewrite cycle is detected.

        ``max_passes`` must be a positive integer. Algebraic simplification is
        optional because it can be expensive and is independent of symmetry
        rewriting.
        """
        if (
            not isinstance(max_passes, Integral)
            or isinstance(max_passes, bool)
            or max_passes < 1
        ):
            raise ValueError("max_passes must be a positive integer.")
        if not isinstance(algebraic, bool):
            raise TypeError("algebraic must be a boolean.")

        original = expression
        result = sp.sympify(unwrap(expression))
        seen = {result}

        for _ in range(int(max_passes)):
            updated = self.simplify_propagators(result)
            if updated == result or updated in seen:
                break
            seen.add(updated)
            result = sp.sympify(unwrap(updated))

        if algebraic:
            result = sp.simplify(result)

        return _rewrap_like(original, result)
