"""Geometry-aware symbolic propagators and their registered symmetries.

A Propagator is a source/definition. Evaluations return the ordinary TNT
field wrappers: SymbolicScalar, SymbolicVector, or SymbolicMatrix.
Symmetry reduction is explicit and is handled by PropagatorSimplifier.
"""
from __future__ import annotations

import keyword
from numbers import Integral
from typing import Sequence

import sympy as sp

from .expressions import (
    SymbolicExpression,
    SymbolicScalar,
    SymbolicVector,
    SymbolicMatrix,
    unwrap,
    _ordered_free_symbols,
)


def _scalar(value):
    value = unwrap(value)
    if isinstance(value, sp.MatrixBase):
        raise TypeError("Expected a scalar symbolic argument.")
    result = sp.sympify(value)
    if not isinstance(result, sp.Basic):
        raise TypeError("Expected a scalar SymPy expression.")
    return result


def _metadata(arguments, variables=None, parameters=None):
    if variables is None:
        variables = _ordered_free_symbols(arguments)
    return {"variables": variables, "parameters": parameters}


def _validate_name(name):
    if not isinstance(name, str):
        raise TypeError("Propagator name must be a string.")
    if not name or not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError("Propagator name must be a valid non-empty identifier.")
    return name


def _rewrap_like(original, result):
    """Preserve wrapper geometry and metadata after symmetry rewriting."""
    if isinstance(original, SymbolicScalar):
        return SymbolicScalar(
            result, name=original.name, variables=original.variables,
            parameters=original.parameters,
        )
    if isinstance(original, SymbolicVector):
        return SymbolicVector(
            result, name=original.name, variables=original.variables,
            parameters=original.parameters,
        )
    if isinstance(original, SymbolicMatrix):
        return SymbolicMatrix(
            result, name=original.name, variables=original.variables,
            parameters=original.parameters,
        )
    if isinstance(original, SymbolicExpression):
        return SymbolicExpression(
            result, name=original.name, variables=original.variables,
            parameters=original.parameters,
        )
    return result


class _PropagatorComponent:
    """Callable handle for one vector or matrix component."""

    def __init__(self, propagator, indices):
        self.propagator = propagator
        self.indices = tuple(indices)

    def __call__(self, *arguments):
        return self.propagator._component_value(self.indices, *arguments)

    def __repr__(self):
        return f"{self.propagator.name}{self.indices}"


class PropagatorSymmetry:
    """Pattern rewrite ``G(target_args) = factor * G(source_args)``.

    Symbols in ``target_args`` act as pattern variables. The same symbol
    appearing more than once must match the same expression. ``canonical``
    is useful for index-exchange rules: it chooses one orientation and avoids
    endlessly swapping the indices back and forth.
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
        self.target_args = tuple(_scalar(x) for x in target_args)
        self.source_args = tuple(_scalar(x) for x in source_args)
        self.factor = _scalar(factor)
        if len(self.target_args) != len(self.source_args):
            raise ValueError("target_args and source_args must have equal lengths.")
        if not isinstance(canonical, bool):
            raise TypeError("canonical must be a boolean.")
        self.canonical = canonical

    @staticmethod
    def _match(pattern, value, substitutions):
        if isinstance(pattern, sp.Symbol):
            if pattern in substitutions:
                return sp.simplify(substitutions[pattern] - value) == 0
            substitutions[pattern] = value
            return True
        if pattern == value:
            return True
        # Match a simple signed-symbol pattern against a numeric value as well,
        # e.g. -k against 0 (important for odd/antisymmetric zero modes).
        pattern_symbols = tuple(pattern.free_symbols)
        if value.is_number and len(pattern_symbols) == 1:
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
        local = dict(substitutions)
        for p_arg, v_arg in zip(pattern.args, value.args):
            if not PropagatorSymmetry._match(p_arg, v_arg, local):
                return False
        substitutions.update(local)
        return True

    @staticmethod
    def _sort_key(args):
        return tuple(sp.default_sort_key(arg) for arg in args)

    def apply_with_factor(self, call):
        if not isinstance(call, sp.Function) or len(call.args) != len(self.target_args):
            return None
        substitutions = {}
        for pattern, value in zip(self.target_args, call.args):
            if not self._match(pattern, value, substitutions):
                return None
        new_args = tuple(x.subs(substitutions, simultaneous=True)
                         for x in self.source_args)
        if (self.canonical and new_args != call.args
                and self._sort_key(new_args) >= self._sort_key(call.args)):
            return None
        return self.factor, call.func(*new_args)

    def apply(self, call):
        """Apply this symmetry and return the fully weighted expression.

        Returns ``None`` when the rule does not match. Use
        :meth:`apply_with_factor` when the factor and transformed call are
        needed separately.
        """
        result = self.apply_with_factor(call)
        if result is None:
            return None
        factor, transformed_call = result
        return factor * transformed_call

    def __repr__(self):
        return (f"PropagatorSymmetry(name={self.name!r}, "
                f"target_args={self.target_args!r}, source_args={self.source_args!r}, "
                f"factor={self.factor!r}, canonical={self.canonical!r})")


class Propagator:
    """Define a scalar-, vector-, or matrix-valued propagator.

    Abstract propagators:
        ``G = Propagator("G", kind="scalar")``
        ``V = Propagator("V", kind="vector", dimension=3)``
        ``M = Propagator("M", kind="matrix", shape=(3, 3))``

    Calling a propagator evaluates its independent variables and returns the
    corresponding TNT field wrapper. Component handles are callable:
    ``V[0](k,t)`` and ``M[0,1](k,t)``.

    ``variables`` records the independent-variable order for explicit
    expressions. For abstract propagators, any number of evaluation arguments
    is accepted unless ``variables`` was supplied, in which case the count is
    checked. ``momentum`` and ``time`` are optional labels used by convenience
    symmetry methods; they do not impose symmetries.
    """

    _KINDS = {"scalar", "vector", "matrix"}

    def __init__(
        self,
        name="G",
        matrix=False,
        expression=None,
        momentum=None,
        time=None,
        *,
        frequency=None,
        kind=None,
        vector=False,
        dimension=None,
        shape=None,
        rows=None,
        cols=None,
        variables=None,
        parameters=None,
    ):
        self.name = _validate_name(name)
        if not isinstance(matrix, bool) or not isinstance(vector, bool):
            raise TypeError("matrix and vector selectors must be booleans.")
        if matrix and vector:
            raise ValueError("Choose only one of matrix=True or vector=True.")
        if kind is None:
            kind = "matrix" if matrix else ("vector" if vector else None)
        elif matrix or vector:
            raise ValueError("Use either kind= or the matrix/vector selector, not both.")

        inferred = self._infer_kind(expression) if expression is not None else None
        if kind is None:
            kind = inferred or "scalar"
        if kind not in self._KINDS:
            raise ValueError(f"kind must be one of {sorted(self._KINDS)}.")
        if inferred is not None and inferred != kind:
            raise TypeError(f"Propagator kind {kind!r} conflicts with expression geometry.")

        self.kind = kind
        self.matrix = kind == "matrix"  # retained as a convenient query attribute
        self.vector = kind == "vector"
        self.momentum = None if momentum is None else _scalar(momentum)
        self.time = None if time is None else _scalar(time)
        self.frequency = None if frequency is None else _scalar(frequency)
        if self.time is not None and self.frequency is not None:
            raise ValueError("Specify time or frequency, not both.")
        if variables is None:
            second_variable = self.time if self.time is not None else self.frequency
            if self.momentum is not None and second_variable is not None:
                variables = (self.momentum, second_variable)
        if variables is None:
            self.variables = None
        elif isinstance(variables, sp.Symbol):
            self.variables = (variables,)
        else:
            self.variables = tuple(_scalar(v) for v in variables)
        self.parameters = None if parameters is None else tuple(_scalar(p) for p in parameters)
        self.symmetries = []
        self.function = sp.Function(self.name)

        if dimension is not None and (not isinstance(dimension, Integral)
                                      or isinstance(dimension, bool) or dimension < 1):
            raise ValueError("dimension must be a positive integer.")
        if shape is not None:
            if len(shape) != 2 or any(not isinstance(x, Integral) or isinstance(x, bool) or x < 1
                                      for x in shape):
                raise ValueError("shape must contain two positive integers.")
            shape = tuple(int(x) for x in shape)
        if rows is not None or cols is not None:
            if rows is None or cols is None:
                raise ValueError("Specify both rows and cols.")
            if shape is not None:
                raise ValueError("Specify shape or rows/cols, not both.")
            shape = (rows, cols)

        if self.kind == "scalar":
            if dimension is not None or shape is not None:
                raise ValueError("Scalar propagators do not have a dimension or shape.")
            self.shape = None
        elif self.kind == "vector":
            if shape is not None:
                raise ValueError("Vector propagators use dimension, not shape.")
            if expression is not None:
                inferred_dim = self._as_vector(expression).rows
                if dimension is not None and int(dimension) != inferred_dim:
                    raise ValueError("dimension does not match the supplied vector expression.")
                dimension = inferred_dim
            if dimension is None:
                raise ValueError("A vector propagator requires dimension= or an expression.")
            self.shape = (int(dimension), 1)
        else:
            if dimension is not None:
                if shape is not None:
                    raise ValueError("Specify dimension or shape, not both, for a matrix.")
                shape = (int(dimension), int(dimension))
            if expression is not None:
                inferred_shape = sp.Matrix(unwrap(expression)).shape
                if shape is not None and tuple(shape) != inferred_shape:
                    raise ValueError("shape does not match the supplied matrix expression.")
                shape = inferred_shape
            if shape is None:
                raise ValueError("A matrix propagator requires shape= or an expression.")
            self.shape = tuple(shape)

        self.expression = None if expression is None else self._validate_expression(expression)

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
            m = sp.Matrix(raw)
            return "vector" if m.rows == 1 or m.cols == 1 else "matrix"
        return "scalar"

    @staticmethod
    def _as_vector(expression):
        return SymbolicVector(unwrap(expression)).expr

    def _validate_expression(self, expression):
        raw = unwrap(expression)
        if self.kind == "scalar":
            return _scalar(raw)
        if self.kind == "vector":
            return self._as_vector(raw)
        matrix = sp.Matrix(raw)
        if matrix.shape != self.shape:
            raise ValueError(f"Expected matrix shape {self.shape}, got {matrix.shape}.")
        return matrix.applyfunc(_scalar)

    @property
    def nargs(self):
        """Number of independent-variable arguments (indices excluded)."""
        if self.variables is not None:
            return len(self.variables)
        return None

    def _check_arguments(self, arguments):
        arguments = tuple(_scalar(arg) for arg in arguments)
        if self.variables is not None and len(arguments) != len(self.variables):
            raise TypeError(
                f"{self.name} expects {len(self.variables)} independent-variable "
                f"arguments, received {len(arguments)}."
            )
        return arguments

    def _call_atom(self, indices, arguments):
        return self.function(*(tuple(indices) + tuple(arguments)))

    def _component_value(self, indices, *arguments):
        if self.kind == "scalar":
            raise TypeError("A scalar propagator has no indexed components.")
        if self.kind == "vector":
            if len(indices) != 1:
                raise IndexError("A vector component requires one index.")
            index = self._validate_index(indices[0], self.shape[0])
        else:
            if len(indices) != 2:
                raise IndexError("A matrix component requires two indices.")
            index = tuple(self._validate_index(x, n) for x, n in zip(indices, self.shape))
        arguments = self._check_arguments(arguments)
        if self.expression is None:
            call = self._call_atom((index,) if isinstance(index, Integral) else index, arguments)
            return SymbolicScalar(call, name=f"{self.name} component",
                                  **_metadata(arguments, parameters=self.parameters))
        value = self.expression[index, 0] if self.kind == "vector" else self.expression[index]
        value = self._evaluate_explicit(value, arguments)
        return SymbolicScalar(value, name=f"{self.name} component",
                              **_metadata(arguments, parameters=self.parameters))

    @staticmethod
    def _validate_index(index, size):
        if isinstance(index, bool):
            raise TypeError("Boolean values are not valid component indices.")
        index = sp.sympify(index)
        if index.is_Integer:
            index = int(index)
            if not 0 <= index < size:
                raise IndexError(f"Component index {index} is outside [0, {size - 1}].")
            return index
        if index.is_integer is False:
            raise TypeError("Component indices must be integers.")
        return index

    def _evaluate_explicit(self, expression, arguments):
        if self.variables is None:
            if arguments:
                raise ValueError(
                    "Evaluating an explicit propagator requires variables=(...)."
                )
            return expression
        replacements = dict(zip(self.variables, arguments))
        return expression.xreplace(replacements)

    def __call__(self, *arguments):
        """Evaluate the full propagator at its independent-variable arguments."""
        arguments = self._check_arguments(arguments)
        metadata = _metadata(arguments, parameters=self.parameters)
        if self.kind == "scalar":
            if self.expression is None:
                return SymbolicScalar(self.function(*arguments), name=self.name, **metadata)
            return SymbolicScalar(self._evaluate_explicit(self.expression, arguments),
                                  name=self.name, **metadata)
        if self.kind == "vector":
            if self.expression is None:
                values = [self.function(i, *arguments) for i in range(self.shape[0])]
            else:
                values = [self._evaluate_explicit(self.expression[i, 0], arguments)
                          for i in range(self.shape[0])]
            return SymbolicVector(values, name=self.name, **metadata)
        if self.expression is None:
            values = [[self.function(i, j, *arguments)
                       for j in range(self.shape[1])]
                      for i in range(self.shape[0])]
        else:
            values = [[self._evaluate_explicit(self.expression[i, j], arguments)
                       for j in range(self.shape[1])]
                      for i in range(self.shape[0])]
        return SymbolicMatrix(values, name=self.name, **metadata)

    def __getitem__(self, index):
        if self.kind == "scalar":
            raise TypeError("A scalar propagator cannot be indexed.")
        if self.kind == "vector":
            if isinstance(index, tuple):
                if len(index) != 1:
                    raise IndexError("A vector propagator requires one component index.")
                index = index[0]
            return _PropagatorComponent(self, (index,))
        if not isinstance(index, tuple) or len(index) != 2:
            raise IndexError("A matrix propagator requires two indices: G[i, j].")
        return _PropagatorComponent(self, index)

    def element(self, *indices):
        """Alias for obtaining a callable component handle."""
        if self.kind == "scalar":
            if indices:
                raise IndexError("A scalar propagator has no component indices.")
            return self
        if self.kind == "vector" and len(indices) == 1:
            return self[indices[0]]
        if self.kind == "matrix" and len(indices) == 2:
            return self[indices[0], indices[1]]
        raise IndexError("Incorrect number of component indices.")

    def add_symmetry(self, symmetry=None, *, name=None, target_args=None,
                     source_args=None, factor=1, canonical=False):
        """Register a PropagatorSymmetry, or define one from its patterns."""
        if symmetry is None:
            symmetry = PropagatorSymmetry(name or "custom", target_args, source_args,
                                          factor=factor, canonical=canonical)
        if not isinstance(symmetry, PropagatorSymmetry):
            raise TypeError("symmetry must be a PropagatorSymmetry instance.")
        if self.variables is not None:
            expected = (0 if self.kind == "scalar" else
                        1 if self.kind == "vector" else 2) + len(self.variables)
            if len(symmetry.target_args) != expected:
                raise ValueError(
                    f"This {self.kind} propagator symmetry requires {expected} total "
                    "arguments (component indices followed by field arguments)."
                )
        self.symmetries.append(symmetry)
        return symmetry

    @staticmethod
    def _sign(sign):
        if sign not in (-1, 1):
            raise ValueError("sign must be +1 or -1.")
        return sp.Integer(sign)

    def _symmetry_patterns(self):
        """Return placeholders for component indices and declared variables."""
        if self.variables is None:
            raise ValueError(
                "Declare variables=(...) (or momentum= and time=) before "
                "registering built-in propagator symmetries."
            )
        n_indices = 0 if self.kind == "scalar" else (1 if self.kind == "vector" else 2)
        indices = tuple(sp.Symbol(f"_G_i{n}") for n in range(n_indices))
        variables = tuple(sp.Symbol(f"_G_x{n}") for n in range(len(self.variables)))
        return indices, variables

    def add_variable_parity(self, variable, sign=1):
        """Register even/odd parity under reversal of one field argument.

        ``variable`` can be its position in ``variables`` or the actual symbol.
        """
        sign = self._sign(sign)
        if self.variables is None:
            raise ValueError("Set variables=... before using variable parity helpers.")
        if isinstance(variable, Integral):
            position = int(variable)
        else:
            variable = _scalar(variable)
            if variable not in self.variables:
                raise ValueError(f"{variable} is not a declared propagator variable.")
            position = self.variables.index(variable)
        if not 0 <= position < len(self.variables):
            raise IndexError("Variable position is out of range.")
        indices, variables = self._symmetry_patterns()
        target = list(indices + variables)
        source = list(target)
        target[len(indices) + position] = -variables[position]
        return self.add_symmetry(
            name=f"parity_{position}", target_args=target, source_args=source,
            factor=sign,
        )

    def add_momentum_parity(self, sign=1):
        """Register G(...,-k,...) = sign G(...,k,...)."""
        if self.momentum is None:
            raise ValueError("Set momentum=... when constructing the propagator.")
        return self.add_variable_parity(self.variables.index(self.momentum), sign)

    def add_time_parity(self, sign=1):
        """Register G(...,-t) = sign G(...,t)."""
        if self.time is None:
            raise ValueError("Set time=... when constructing the propagator.")
        return self.add_variable_parity(self.variables.index(self.time), sign)

    def add_frequency_parity(self, sign=1):
        """Register G(...,-omega) = sign G(...,omega)."""
        if self.frequency is None:
            raise ValueError("Set frequency=... when constructing the propagator.")
        return self.add_variable_parity(self.variables.index(self.frequency), sign)

    def add_index_exchange(self, sign=1):
        """Register G_ij(x) = sign G_ji(x), canonicalizing index order."""
        if self.kind != "matrix":
            raise TypeError("Index exchange is available only for matrix propagators.")
        indices, variables = self._symmetry_patterns()
        i, j = indices
        return self.add_symmetry(
            name="index_exchange",
            target_args=(i, j) + variables,
            source_args=(j, i) + variables,
            factor=self._sign(sign),
            canonical=True,
        )

    def add_momentum_index_exchange(self, sign=1):
        """Register G_ji(-k,...) = sign G_ij(k,...)."""
        if self.kind != "matrix":
            raise TypeError("Momentum/index exchange requires a matrix propagator.")
        if self.momentum is None or self.variables is None:
            raise ValueError("Set momentum= and variables= when constructing the propagator.")
        indices, variables = self._symmetry_patterns()
        i, j = indices
        k_position = self.variables.index(self.momentum)
        target_variables = list(variables)
        target_variables[k_position] = -variables[k_position]
        return self.add_symmetry(
            name="momentum_index_exchange",
            target_args=(j, i) + tuple(target_variables),
            source_args=(i, j) + variables,
            factor=self._sign(sign),
        )

    def add_time_index_exchange(self, sign=1):
        """Register G_ij(...,-t) = sign G_ji(...,t)."""
        if self.kind != "matrix":
            raise TypeError("Time/index exchange requires a matrix propagator.")
        if self.time is None or self.variables is None:
            raise ValueError("Set time= and variables= when constructing the propagator.")
        indices, variables = self._symmetry_patterns()
        i, j = indices
        t_position = self.variables.index(self.time)
        target_variables = list(variables)
        target_variables[t_position] = -variables[t_position]
        return self.add_symmetry(
            name="time_index_exchange",
            target_args=(i, j) + tuple(target_variables),
            source_args=(j, i) + variables,
            factor=self._sign(sign),
        )

    def add_default_symmetries(self, *, momentum_parity=None, time_parity=None,
                               index_exchange=None, momentum_index_exchange=None,
                               time_index_exchange=None):
        """Register selected standard symmetries; None means no assumption."""
        options = (
            ("momentum_parity", momentum_parity, self.add_momentum_parity),
            ("time_parity", time_parity, self.add_time_parity),
            ("index_exchange", index_exchange, self.add_index_exchange),
            ("momentum_index_exchange", momentum_index_exchange,
             self.add_momentum_index_exchange),
            ("time_index_exchange", time_index_exchange, self.add_time_index_exchange),
        )
        for _name, sign, method in options:
            if sign is not None:
                method(sign)
        return self

    def clear_symmetries(self):
        self.symmetries.clear()
        return self

    def set_expression(self, expression, variables=None):
        if variables is not None:
            self.variables = tuple(_scalar(v) for v in variables)
        inferred = self._infer_kind(expression)
        if inferred != self.kind:
            raise TypeError("Expression geometry does not match propagator kind.")
        self.expression = self._validate_expression(expression)
        return self

    def display(self):
        print(f"Propagator: {self.name}")
        print(f"Geometry: {self.kind}")
        print(f"Shape: {self.shape}")
        print(f"Variables: {self.variables}")
        print("Registered symmetries:")
        if not self.symmetries:
            print("  (none)")
        for symmetry in self.symmetries:
            print(f"  - {symmetry}")
        return self

    def __repr__(self):
        return (f"Propagator(name={self.name!r}, kind={self.kind!r}, "
                f"shape={self.shape!r}, symmetries={len(self.symmetries)})")


class PropagatorSimplifier:
    """Simplify expressions using only explicitly registered propagator rules."""

    def __init__(self, propagators=None):
        self.propagators = []
        if propagators is not None:
            if isinstance(propagators, Propagator):
                propagators = [propagators]
            for propagator in propagators:
                self.add_propagator(propagator)

    def add_propagator(self, propagator):
        if not isinstance(propagator, Propagator):
            raise TypeError("Expected a Propagator instance.")
        if any(p.function == propagator.function for p in self.propagators):
            existing = next(p for p in self.propagators if p.function == propagator.function)
            if existing is propagator:
                return self
            raise ValueError(f"A propagator named {propagator.name!r} is already registered.")
        self.propagators.append(propagator)
        return self

    def _rewrite_call(self, atom):
        for propagator in self.propagators:
            if atom.func != propagator.function:
                continue
            current = atom
            total_factor = sp.Integer(1)
            for symmetry in propagator.symmetries:
                result = symmetry.apply_with_factor(current)
                if result is not None:
                    factor, transformed = result
                    if transformed == current and factor != 1:
                        return sp.Integer(0)
                    total_factor *= factor
                    current = transformed
            return total_factor * current
        return atom

    def simplify_propagators(self, expression):
        original = expression
        raw = sp.sympify(unwrap(expression))
        known = {p.function for p in self.propagators}
        replacements = {}
        for atom in raw.atoms(sp.Function):
            if atom.func in known:
                updated = self._rewrite_call(atom)
                if updated != atom:
                    replacements[atom] = updated
        result = raw.xreplace(replacements)
        return _rewrap_like(original, result)

    def simplify(self, expression, algebraic=False, max_passes=10):
        if not isinstance(max_passes, Integral) or isinstance(max_passes, bool) or max_passes < 1:
            raise ValueError("max_passes must be a positive integer.")
        if not isinstance(algebraic, bool):
            raise TypeError("algebraic must be a boolean.")
        original = expression
        result = sp.sympify(unwrap(expression))
        seen = {result}
        for _ in range(int(max_passes)):
            updated = sp.sympify(unwrap(self.simplify_propagators(result)))
            if updated == result or updated in seen:
                break
            seen.add(updated)
            result = updated
        if algebraic:
            result = sp.simplify(result)
        return _rewrap_like(original, result)
