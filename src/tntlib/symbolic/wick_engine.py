"""Gaussian Wick-contraction engine for scalar and vector noise fields.

Noise fields are defined in :mod:`noise`. This module evaluates Gaussian
expectations using registered two-point covariances. Propagator definitions
and symmetry rewriting are intentionally kept separate.

The engine supports commuting classical Gaussian fields, scalar and
component-resolved vector noise, optional nonzero means, and symbolic
covariances. A covariance matrix can be registered in one operation.
"""

from __future__ import annotations

from functools import lru_cache

import sympy as sp

from .expressions import (
    SymbolicExpression,
    SymbolicVector,
    SymbolicMatrix,
    SymbolicObject,
    unwrap,
)
from .noise import Noise


def _scalar(value, label="value"):
    """Unwrap and sympify a scalar input."""
    value = unwrap(value)
    if isinstance(value, sp.MatrixBase):
        raise TypeError(f"{label} must be a scalar expression.")
    result = sp.sympify(value)
    if isinstance(result, sp.MatrixBase):
        raise TypeError(f"{label} must be a scalar expression.")
    return result


def _rewrap_matrix(original, result):
    """Preserve wrapper identity and distinguish row/column vectors."""
    if isinstance(original, SymbolicVector):
        return SymbolicVector(result, name=original.name)
    if isinstance(original, SymbolicMatrix):
        return original._new(result)
    if isinstance(original, SymbolicObject):
        if result.rows == 1 or result.cols == 1:
            return SymbolicVector(result, name=original.name)
        return SymbolicMatrix(result, name=original.name)
    if result.rows == 1 or result.cols == 1:
        return SymbolicVector(result)
    return SymbolicMatrix(result)


class WickEngine:
    """Evaluate expectations of expressions in registered Gaussian fields.

    Parameters
    ----------
    field_name : str, default ``"Psi"``
        Backward-compatible name for a default scalar field function.
    noise : Noise, optional
        Register a scalar or vector ``Noise`` object as the primary field.

    Notes
    -----
    For scalar noise, register a contraction directly::

        xi = Noise("xi")
        wick = WickEngine(noise=xi)
        wick.add_contraction(xi(t), xi(s), C)

    For vector noise, register its covariance matrix::

        xi = Noise("xi", vector=True, dimension=2)
        wick = WickEngine(noise=xi)
        wick.add_covariance(xi, C)  # <xi_a xi_b> = C[a, b]

    The covariance-matrix helper uses the same additional field arguments
    on both sides. For unequal-time or otherwise argument-dependent
    covariances, use ``add_contraction`` for each component pair.

    ``Noise.mean`` is interpreted as the Gaussian mean. If it is omitted,
    the field is assumed to be centered. Registered contractions represent
    covariances of the centered fluctuations.
    """

    def __init__(self, field_name="Psi", noise=None):
        self.fields = {}
        self.contractions = {}
        self._cache = {}

        if noise is not None:
            if not isinstance(noise, Noise):
                raise TypeError("noise must be a Noise instance.")
            self.register_noise(noise)
            self.field = noise.function
        else:
            if not isinstance(field_name, str) or not field_name:
                raise ValueError("field_name must be a non-empty string.")
            self.field = sp.Function(field_name)
            self.fields[self.field] = None

    def register_noise(self, noise):
        """Register a ``Noise`` field with this engine."""
        if not isinstance(noise, Noise):
            raise TypeError("Expected a Noise instance.")

        existing = self.fields.get(noise.function)
        if (
            noise.function in self.fields
            and existing is not None
            and existing is not noise
        ):
            raise ValueError(
                f"A field named {noise.name!r} is already registered."
            )

        self.fields[noise.function] = noise
        if len(self.fields) == 1:
            self.field = noise.function
        self._cache.clear()
        return self

    def field_at(self, *args):
        """Construct a value of the primary registered field."""
        noise = self.fields.get(self.field)
        if isinstance(noise, Noise):
            return noise(*args)
        return self.field(*[_scalar(arg, "field argument") for arg in args])

    @staticmethod
    def _canonical_pair(field1, field2):
        """Canonical unordered pair for commuting classical fields."""
        first = sp.sympify(unwrap(field1))
        second = sp.sympify(unwrap(field2))
        return tuple(sorted((first, second), key=sp.default_sort_key))

    def _is_registered_field(self, value):
        return getattr(value, "func", None) in self.fields

    def _registered_calls(self, expression):
        """Find all registered field calls occurring anywhere in expression."""
        return {
            atom
            for atom in expression.atoms(sp.Function)
            if atom.func in self.fields
        }

    def add_contraction(self, field1, field2, covariance):
        """Register the centered covariance ``<field1 fluctuation * field2 fluctuation>``.

        The two field calls must belong to fields registered with this engine.
        Classical fields commute, so the pair is stored without an ordering.
        """
        field1 = sp.sympify(unwrap(field1))
        field2 = sp.sympify(unwrap(field2))

        if not (
            self._is_registered_field(field1)
            and self._is_registered_field(field2)
        ):
            raise ValueError(
                "Both contraction arguments must be generated by fields "
                "registered with this WickEngine."
            )

        covariance = _scalar(covariance, "Wick contraction")
        key = self._canonical_pair(field1, field2)
        self.contractions[key] = covariance
        self._cache.clear()
        return self

    def add_covariance_matrix(self, noise, covariance, *field_args, args=None):
        r"""Register all component contractions from a covariance matrix.

        For a vector ``Noise`` field this registers

        .. math:: \langle \xi_a(\mathbf{x})\xi_b(\mathbf{x})\rangle_c
                  = C_{ab}

        for every component pair ``(a, b)``. Any additional arguments are
        passed identically to both field components, e.g. ``t`` in
        ``xi(a, t)``. The matrix must be square and symmetric.
        """
        if not isinstance(noise, Noise) or not noise.vector:
            raise TypeError("noise must be a vector Noise instance.")
        if args is not None:
            if field_args:
                raise TypeError("Pass field arguments positionally or with args=, not both.")
            if not isinstance(args, (tuple, list)):
                raise TypeError("args must be a tuple or list of field arguments.")
            field_args = tuple(args)
        if noise.function not in self.fields or self.fields[noise.function] is not noise:
            raise ValueError("Register this Noise field with the engine first.")

        matrix = sp.Matrix(unwrap(covariance))
        if matrix.rows == 0 or matrix.rows != matrix.cols:
            raise ValueError("The covariance matrix must be non-empty and square.")
        if noise.dimension is not None and matrix.rows != noise.dimension:
            raise ValueError(
                "Covariance matrix dimension does not match the noise field."
            )

        for i in range(matrix.rows):
            for j in range(i, matrix.cols):
                difference = sp.simplify(matrix[i, j] - matrix[j, i])
                if difference != 0:
                    raise ValueError(
                        "A covariance matrix for commuting real fields "
                        "must be symmetric."
                    )

        # Validate and stage all entries before mutating engine state.
        staged = []
        for i in range(matrix.rows):
            for j in range(i, matrix.cols):
                first = noise.component(i, *field_args)
                second = noise.component(j, *field_args)
                staged.append((
                    self._canonical_pair(first, second),
                    _scalar(matrix[i, j], "covariance matrix entry"),
                ))

        if noise.mean is not None and noise.mean.size != matrix.rows:
            raise ValueError(
                "The noise mean dimension does not match the covariance matrix."
            )

        self.contractions.update(staged)
        self._cache.clear()
        return self

    def add_covariance(self, noise, covariance, *field_args, args=None):
        """Register a scalar variance or a vector covariance matrix.

        For scalar noise, ``covariance`` is a scalar and the contraction is
        registered for ``noise(*field_args)`` with itself. For vector noise,
        ``covariance`` is a square component covariance matrix and is
        delegated to :meth:`add_covariance_matrix`.
        """
        if not isinstance(noise, Noise):
            raise TypeError("noise must be a Noise instance.")
        if args is not None:
            if field_args:
                raise TypeError("Pass field arguments positionally or with args=, not both.")
            if not isinstance(args, (tuple, list)):
                raise TypeError("args must be a tuple or list of field arguments.")
            field_args = tuple(args)

        if noise.vector:
            return self.add_covariance_matrix(
                noise, covariance, *field_args
            )

        if noise.function not in self.fields or self.fields[noise.function] is not noise:
            raise ValueError("Register this Noise field with the engine first.")
        if len(field_args) == 1 and isinstance(field_args[0], (tuple, list)):
            field_args = tuple(field_args[0])

        field = noise(*field_args)
        self.add_contraction(field, field, covariance)
        return self

    # Alias for discoverability and compatibility with either naming style.
    register_covariance = add_covariance

    def contraction(self, field1, field2):
        """Return a previously registered centered covariance."""
        key = self._canonical_pair(field1, field2)
        if key not in self.contractions:
            raise KeyError(
                f"No contraction registered for {field1} and {field2}."
            )
        return self.contractions[key]

    def _extract_fields(self, term):
        """Extract multiplicative field occurrences from one expanded term.

        Noise inside nonlinear functions, denominators, exponents, etc. is
        rejected: ordinary Gaussian Wick pairing does not evaluate arbitrary
        nonlinear functions of Gaussian variables.
        """
        fields = []
        prefactor_factors = []

        for base, power in term.as_powers_dict().items():
            if self._is_registered_field(base):
                if any(
                    self._is_registered_field(atom)
                    for argument in base.args
                    for atom in argument.atoms(sp.Function)
                ):
                    raise ValueError(
                        "Composite noise arguments are not supported; "
                        "noise fields must have deterministic arguments."
                    )
                if not power.is_Integer or power < 0:
                    raise ValueError(
                        "Only nonnegative integer powers of Gaussian fields "
                        "are supported."
                    )
                fields.extend([base] * int(power))
            else:
                prefactor_factors.append(base ** power)

        prefactor = sp.Mul(*prefactor_factors)
        if self._registered_calls(prefactor):
            raise ValueError(
                "Registered noise fields must appear as multiplicative "
                "factors with nonnegative integer powers. Nonlinear or "
                "composite functions of noise are not supported."
            )

        return fields, prefactor

    def _mean_of(self, field_call):
        """Return the mean associated with one registered field occurrence."""
        noise = self.fields.get(field_call.func)
        if not isinstance(noise, Noise) or noise.mean is None:
            return sp.Integer(0)

        if not noise.vector:
            return noise.mean.expr

        component = field_call.args[0]
        if not component.is_Integer:
            raise ValueError(
                "A vector-field mean requires a concrete integer component "
                "index; substitute the component index first."
            )

        index = int(component)
        mean_vector = noise.mean.expr
        if not 0 <= index < mean_vector.rows:
            raise IndexError(
                f"Mean component {index} is outside "
                f"[0, {mean_vector.rows - 1}]."
            )
        return mean_vector[index, 0]

    def _wick_product(self, fields):
        """Evaluate a Gaussian moment with memoized recursive pairings.

        The recurrence includes a mean term, so it handles both centered and
        non-centered Gaussian fields. Covariances registered by this engine
        are centered covariances.
        """
        fields = tuple(sorted(tuple(fields), key=sp.default_sort_key))
        if not fields:
            return sp.Integer(1)

        if fields in self._cache:
            return self._cache[fields]

        # A centered odd Gaussian moment vanishes without requiring any
        # pairwise covariance lookups.
        if len(fields) % 2 and all(self._mean_of(field) == 0 for field in fields):
            self._cache[fields] = sp.Integer(0)
            return sp.Integer(0)

        first = fields[0]
        remaining_all = fields[1:]

        # Pair the first occurrence with every other occurrence.
        result = sp.Integer(0)
        if remaining_all:
            result += self._mean_of(first) * self._wick_product(remaining_all)

            for j, second in enumerate(remaining_all):
                remaining = remaining_all[:j] + remaining_all[j + 1:]
                result += (
                    self.contraction(first, second)
                    * self._wick_product(remaining)
                )
        else:
            result += self._mean_of(first)

        # Keep intermediate expressions factored. Expanding at every
        # recursive level can dominate the Wick contraction cost.
        self._cache[fields] = result
        return result

    def _average_scalar(self, expression, expand=True):
        expression = sp.sympify(expression)
        if expand:
            expression = sp.expand(expression)

        result = sp.Integer(0)
        for term in sp.Add.make_args(expression):
            fields, prefactor = self._extract_fields(term)
            if not fields:
                result += term
            else:
                result += prefactor * self._wick_product(fields)

        return sp.expand(result)

    def average(self, expression, expand=True):
        """Calculate the Gaussian expectation of a scalar/vector/matrix.

        Scalar expressions return scalar SymPy expressions. TNT symbolic
        wrappers preserve their wrapper type and name; raw matrices are
        returned as ``SymbolicVector`` or ``SymbolicMatrix`` as appropriate.
        """
        if not isinstance(expand, bool):
            raise TypeError("expand must be a boolean.")

        original = expression
        raw = unwrap(expression)

        if isinstance(raw, sp.MatrixBase):
            averaged = raw.applyfunc(
                lambda entry: self._average_scalar(entry, expand=expand)
            )
            return _rewrap_matrix(original, averaged)

        result = self._average_scalar(raw, expand=expand)
        if isinstance(original, SymbolicExpression):
            return original._new(result)
        return result

    def pairings(self, fields):
        """Return all perfect pairings of an even-length field sequence.

        This utility explicitly enumerates pairings and is combinatorial;
        :meth:`average` uses memoized recursion instead.
        """
        fields = tuple(sp.sympify(unwrap(field)) for field in fields)
        if len(fields) % 2:
            return []
        if not fields:
            return [[]]

        first = fields[0]
        results = []
        for j in range(1, len(fields)):
            second = fields[j]
            remaining = fields[1:j] + fields[j + 1:]
            for pairing in self.pairings(remaining):
                results.append([(first, second)] + pairing)
        return results

    def clear_cache(self):
        """Clear memoized Gaussian moments."""
        self._cache.clear()
        return self

    def display_contractions(self):
        """Print registered centered covariances and return the engine."""
        print("Registered contractions:")
        if not self.contractions:
            print("  (none)")
        for (field1, field2), covariance in self.contractions.items():
            print(f"  <{field1} {field2}>_c = {covariance}")
        return self
