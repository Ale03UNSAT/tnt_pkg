"""Gaussian Wick-contraction engine for the TNT symbolic field API.

The engine contracts registered :class:`NoiseField` instances. Noise values
are ordinary ``SymbolicScalar``/``SymbolicVector`` wrappers whose underlying
SymPy function calls identify their noise source. Propagators and propagator
symmetries are deliberately independent of Gaussian noise contractions.
"""

from __future__ import annotations

import sympy as sp

from .expressions import (
    SymbolicExpression,
    SymbolicScalar,
    SymbolicVector,
    SymbolicMatrix,
    unwrap,
)
from .noise_field import NoiseField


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
    """Preserve TNT matrix geometry, subclass, name, and symbol metadata."""
    if isinstance(original, (SymbolicVector, SymbolicMatrix)):
        return original._new(result)

    if result.rows == 1 or result.cols == 1:
        return SymbolicVector(result)
    return SymbolicMatrix(result)


class WickEngine:
    """Evaluate Gaussian expectations of registered scalar/vector noise.

    Parameters
    ----------
    field_name : str, default ``"Psi"``
        Optional fallback scalar SymPy function used by ``field_at`` when no
        ``NoiseField`` is supplied. For the new API, prefer ``noise=...``.
    noise : NoiseField, optional
        Register a scalar or vector noise source as the primary field.

    Notes
    -----
    A scalar noise contraction can be registered explicitly::

        xi = NoiseField("xi")
        wick = WickEngine(noise=xi)
        wick.add_contraction(xi(t), xi(s), C)

    For vector noise, register a component covariance matrix::

        xi = NoiseField("xi", vector=True, dimension=2)
        wick = WickEngine(noise=xi)
        wick.add_covariance(xi, C, t)

    The matrix helper registers ``<xi_i(t) xi_j(t)>_c = C[i, j]``.
    For arbitrary argument pairs, use ``set_covariance`` with formal
    argument symbols. The covariance template is then evaluated automatically
    for each pair of noise calls encountered by ``average``.

    ``NoiseField.mean`` supplies the Gaussian mean. If it is omitted, the
    engine treats the field as centered. Registered contractions are centered
    covariances, not raw second moments.
    """

    def __init__(self, field_name="Psi", noise=None):
        self.fields = {}
        self.contractions = {}
        self.covariance_rules = {}
        self._cache = {}

        if noise is not None:
            if not isinstance(noise, NoiseField):
                raise TypeError("noise must be a NoiseField instance.")
            self.register_noise(noise)
            self.field = noise.function
        else:
            if not isinstance(field_name, str) or not field_name:
                raise ValueError("field_name must be a non-empty string.")
            self.field = sp.Function(field_name)
            # None marks the legacy, generic scalar field (not a NoiseField).
            self.fields[self.field] = None

    def register_noise(self, noise):
        """Register a ``NoiseField`` source with this engine."""
        if not isinstance(noise, NoiseField):
            raise TypeError("Expected a NoiseField instance.")

        function = noise.function
        existing = self.fields.get(function)
        if function in self.fields and existing is not None and existing is not noise:
            raise ValueError(
                f"A noise field named {noise.name!r} is already registered. "
                "Use distinct names for statistically distinct sources."
            )

        # A SymPy Function is cached by name; guard against an overwritten
        # source marker when a same-named NoiseField was constructed elsewhere.
        source = getattr(function, "_noise_field", None)
        if source is not noise:
            raise ValueError(
                f"The SymPy function for {noise.name!r} is associated with a "
                "different NoiseField. Use a distinct name."
            )

        self.fields[function] = noise
        if len(self.fields) == 1:
            self.field = function
        self._cache.clear()
        return self

    def field_at(self, *args):
        """Construct a value of the primary registered field."""
        noise = self.fields.get(self.field)
        if isinstance(noise, NoiseField):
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

    @staticmethod
    def _is_noise_call(value):
        return getattr(getattr(value, "func", None), "_noise_field", None) is not None

    def _registered_calls(self, expression):
        """Find all registered field calls occurring anywhere in expression."""
        return {
            atom
            for atom in expression.atoms(sp.Function)
            if self._is_registered_field(atom)
        }

    def _unregistered_noise_calls(self, expression):
        """Find NoiseField calls that have not been registered in this engine."""
        return {
            atom
            for atom in expression.atoms(sp.Function)
            if self._is_noise_call(atom) and not self._is_registered_field(atom)
        }

    def add_contraction(self, field1, field2, covariance):
        """Register a centered covariance between two noise-field evaluations.

        Classical noise fields commute, so the pair is stored without ordering.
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
        r"""Register component contractions from a vector-noise covariance.

        Registers ``<xi_i(args) xi_j(args)>_c = C[i, j]`` for all component
        pairs. The covariance matrix must be square and symmetric.
        """
        if not isinstance(noise, NoiseField) or not noise.vector:
            raise TypeError("noise must be a vector NoiseField instance.")

        if args is not None:
            if field_args:
                raise TypeError(
                    "Pass field arguments positionally or with args=, not both."
                )
            if not isinstance(args, (tuple, list)):
                raise TypeError("args must be a tuple or list of field arguments.")
            field_args = tuple(args)

        if noise.function not in self.fields or self.fields[noise.function] is not noise:
            raise ValueError("Register this NoiseField with the engine first.")

        associated_noise = getattr(covariance, "noise", None)
        if associated_noise is not None and associated_noise is not noise:
            raise ValueError(
                "The supplied NoiseCovariance is associated with a different "
                "NoiseField."
            )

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

        # Validate all entries before changing the engine's registrations.
        staged = []
        for i in range(matrix.rows):
            for j in range(i, matrix.cols):
                # Calling component() without field arguments returns a
                # callable handle; here we need the evaluated field values.
                first = noise(i, *field_args)
                second = noise(j, *field_args)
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
        """Register a scalar variance or vector covariance matrix.

        Scalar noise registers the self-contraction at ``noise(*field_args)``.
        Vector noise delegates to :meth:`add_covariance_matrix`.
        """
        if not isinstance(noise, NoiseField):
            raise TypeError("noise must be a NoiseField instance.")

        if args is not None:
            if field_args:
                raise TypeError(
                    "Pass field arguments positionally or with args=, not both."
                )
            if not isinstance(args, (tuple, list)):
                raise TypeError("args must be a tuple or list of field arguments.")
            field_args = tuple(args)

        if noise.vector:
            return self.add_covariance_matrix(noise, covariance, *field_args)

        if noise.function not in self.fields or self.fields[noise.function] is not noise:
            raise ValueError("Register this NoiseField with the engine first.")

        if len(field_args) == 1 and isinstance(field_args[0], (tuple, list)):
            field_args = tuple(field_args[0])

        field = noise(*field_args)
        self.add_contraction(field, field, covariance)
        return self

    register_covariance = add_covariance

    def set_covariance(
        self,
        covariance,
        *,
        noise=None,
        left_args,
        right_args,
    ):
        r"""Set a general covariance rule for arbitrary noise arguments.

        Parameters
        ----------
        covariance : NoiseCovariance, SymPy matrix, or scalar expression
            Covariance template. For vector noise, this must be a square
            component matrix. For scalar noise, this must be a scalar.
        noise : NoiseField, optional
            Noise source. If omitted, it is inferred from ``covariance.noise``.
        left_args, right_args : sequence of SymPy symbols
            Formal argument symbols used by the covariance template, in the
            same order as the arguments (excluding the component index) in
            ``noise(...)`` calls.

        Examples
        --------
        If ``Q[i, j]`` is written using formal symbols ``k, t, q, s``::

            wick.set_covariance(
                Q, left_args=(k, t), right_args=(q, s)
            )

        then a contraction between ``xi(i, -k, t1)`` and
        ``xi(j, q1, s1)`` is obtained by substituting
        ``k -> -k``, ``t -> t1``, ``q -> q1``, and ``s -> s1``.

        Explicit contractions registered with ``add_contraction`` take
        precedence over this general rule.
        """
        if noise is None:
            noise = getattr(covariance, "noise", None)

        if not isinstance(noise, NoiseField):
            raise TypeError(
                "Specify a NoiseField, or associate the NoiseCovariance "
                "with one before calling set_covariance()."
            )
        if noise.function not in self.fields or self.fields[noise.function] is not noise:
            raise ValueError("Register this NoiseField with the engine first.")

        associated_noise = getattr(covariance, "noise", None)
        if associated_noise is not None and associated_noise is not noise:
            raise ValueError(
                "The supplied covariance is associated with a different NoiseField."
            )

        left_args = tuple(left_args)
        right_args = tuple(right_args)
        formal_args = left_args + right_args

        if any(not isinstance(arg, sp.Symbol) for arg in formal_args):
            raise TypeError(
                "left_args and right_args must contain only SymPy symbols."
            )
        if len(set(formal_args)) != len(formal_args):
            raise ValueError(
                "Formal covariance argument symbols must be distinct."
            )
        if len(left_args) != len(right_args):
            raise ValueError(
                "left_args and right_args must have the same number of symbols."
            )

        raw_covariance = unwrap(covariance)
        if noise.vector:
            matrix = sp.Matrix(raw_covariance)
            if matrix.rows == 0 or matrix.rows != matrix.cols:
                raise ValueError(
                    "A vector-noise covariance must be non-empty and square."
                )
            if noise.dimension is not None and matrix.rows != noise.dimension:
                raise ValueError(
                    "Covariance matrix dimension does not match the noise field."
                )
            if noise.mean is not None and noise.mean.size != matrix.rows:
                raise ValueError(
                    "The noise mean dimension does not match the covariance matrix."
                )
            template = matrix.applyfunc(
                lambda entry: _scalar(entry, "covariance matrix entry")
            )
        else:
            template = _scalar(raw_covariance, "noise covariance")

        self.covariance_rules[noise.function] = {
            "noise": noise,
            "template": template,
            "left_args": left_args,
            "right_args": right_args,
        }
        self._cache.clear()
        return self

    def _general_contraction(self, field1, field2):
        """Resolve a contraction from a general covariance template.

        The covariance of classical fields must be invariant under exchanging
        the two complete field evaluations. This check also makes resolution
        independent of the canonical ordering used for memoization.
        """
        if field1.func is not field2.func:
            return None

        rule = self.covariance_rules.get(field1.func)
        if rule is None:
            return None

        noise = rule["noise"]
        template = rule["template"]
        left_args = rule["left_args"]
        right_args = rule["right_args"]

        if noise.vector:
            if len(field1.args) != len(left_args) + 1:
                return None
            if len(field2.args) != len(right_args) + 1:
                return None

            component1, *args1 = field1.args
            component2, *args2 = field2.args
            if not component1.is_Integer or not component2.is_Integer:
                raise ValueError(
                    "A general vector-noise covariance requires concrete "
                    "integer component indices."
                )
            i, j = int(component1), int(component2)
            if not (0 <= i < template.rows and 0 <= j < template.cols):
                raise IndexError("Noise component index is outside the covariance matrix.")
            entry = template[i, j]
            reverse_entry = template[j, i]
        else:
            if len(field1.args) != len(left_args):
                return None
            if len(field2.args) != len(right_args):
                return None
            args1 = list(field1.args)
            args2 = list(field2.args)
            entry = template
            reverse_entry = template

        direct_subs = dict(zip(left_args, args1))
        direct_subs.update(zip(right_args, args2))
        direct = entry.xreplace(direct_subs)

        reverse_subs = dict(zip(left_args, args2))
        reverse_subs.update(zip(right_args, args1))
        reverse = reverse_entry.xreplace(reverse_subs)

        if sp.simplify(direct - reverse) != 0:
            raise ValueError(
                "The general covariance rule must be symmetric under "
                "exchanging its two noise-field arguments."
            )
        return direct

    def contraction(self, field1, field2):
        """Return a registered or generally defined centered covariance."""
        field1 = sp.sympify(unwrap(field1))
        field2 = sp.sympify(unwrap(field2))
        key = self._canonical_pair(field1, field2)

        # Explicit registrations override a general covariance rule.
        if key in self.contractions:
            return self.contractions[key]

        result = self._general_contraction(field1, field2)
        if result is not None:
            return result

        # The canonical pair may have reversed the order of the calls.
        # Try the opposite orientation as well.
        result = self._general_contraction(field2, field1)
        if result is not None:
            return result

        raise KeyError(
            f"No contraction registered for {field1} and {field2}."
        )

    def _extract_fields(self, term):
        """Extract multiplicative field occurrences from one expanded term.

        Noise inside nonlinear functions, denominators, exponents, or noise
        arguments is rejected: ordinary Gaussian Wick pairing only handles
        polynomial products of field evaluations.
        """
        unregistered = self._unregistered_noise_calls(term)
        if unregistered:
            names = ", ".join(sorted({str(atom.func) for atom in unregistered}))
            raise ValueError(
                f"Noise field(s) {names} occur in the expression but are not "
                "registered with this WickEngine."
            )

        fields = []
        prefactor_factors = []

        for base, power in term.as_powers_dict().items():
            if self._is_registered_field(base):
                if any(
                    self._registered_calls(argument)
                    or self._unregistered_noise_calls(argument)
                    for argument in base.args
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
        if self._registered_calls(prefactor) or self._unregistered_noise_calls(prefactor):
            raise ValueError(
                "Noise fields must appear as multiplicative factors with "
                "nonnegative integer powers. Nonlinear or composite functions "
                "of noise are not supported."
            )

        return fields, prefactor

    def _mean_of(self, field_call):
        """Return the mean associated with one registered field occurrence."""
        noise = self.fields.get(field_call.func)
        if not isinstance(noise, NoiseField) or noise.mean is None:
            return sp.Integer(0)

        if not noise.vector:
            return _scalar(noise.mean, "noise mean")

        component = field_call.args[0]
        if not component.is_Integer:
            raise ValueError(
                "A vector-field mean requires a concrete integer component "
                "index; substitute the component index first."
            )

        index = int(component)
        mean_vector = unwrap(noise.mean)
        if not 0 <= index < mean_vector.rows:
            raise IndexError(
                f"Mean component {index} is outside "
                f"[0, {mean_vector.rows - 1}]."
            )
        return mean_vector[index, 0]

    def _wick_product(self, fields):
        """Evaluate a Gaussian moment with memoized recursive pairings."""
        fields = tuple(sorted(tuple(fields), key=sp.default_sort_key))
        if not fields:
            return sp.Integer(1)

        if fields in self._cache:
            return self._cache[fields]

        # A centered odd Gaussian moment vanishes without pairwise lookups.
        if len(fields) % 2 and all(self._mean_of(field) == 0 for field in fields):
            self._cache[fields] = sp.Integer(0)
            return sp.Integer(0)

        first = fields[0]
        remaining_all = fields[1:]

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

        TNT wrappers preserve their geometry, concrete class, name, and
        variable/parameter metadata. Raw matrices are wrapped as vectors or
        matrices according to their shape.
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
        if isinstance(original, (SymbolicScalar, SymbolicVector, SymbolicMatrix)):
            return original._new(result)
        if isinstance(original, SymbolicExpression):
            return original._new(result)
        return result

    def pairings(self, fields):
        """Return all perfect pairings of an even-length field sequence."""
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
