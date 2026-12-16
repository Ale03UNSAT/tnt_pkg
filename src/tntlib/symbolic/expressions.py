"""Generic symbolic objects and wrappers used throughout ``tntlib.symbolic``.

This module deliberately contains no physics-specific objects or solvers.
Field wrappers preserve scalar/vector/matrix geometry through algebra,
component access, argument re-binding and substitution. Noise factors remain
ordinary SymPy undefined-function atoms so statistical contraction can be
handled by the Wick engine.
Dependencies: numpy, sympy
"""
from __future__ import annotations

import numpy as np
import sympy as sp
import re
from pathlib import Path

def unwrap(value):
    # Return the underlying SymPy object for TNT wrappers.
    wrapper_types = tuple(
        cls for cls in (globals().get("SymbolicExpression"),
                        globals().get("_FieldBase"))
        if isinstance(cls, type)
    )
    if wrapper_types and isinstance(value, wrapper_types):
        return value.expr
    # SymPy constructors do not consistently unwrap TNT objects nested inside
    # Python containers. Unwrap recursively before building vectors/matrices.
    if isinstance(value, list):
        return [unwrap(item) for item in value]
    if isinstance(value, tuple):
        return tuple(unwrap(item) for item in value)
    if isinstance(value, dict):
        return {key: unwrap(item) for key, item in value.items()}
    if isinstance(value, sp.MatrixBase):
        return value.applyfunc(unwrap)
    return value


_unwrap = unwrap


def _free_symbols(expression):
    """Return all free symbols contained in a scalar or matrix expression."""
    expression = unwrap(expression)
    if isinstance(expression, sp.MatrixBase):
        return set().union(*(entry.free_symbols for entry in expression)) if expression.rows * expression.cols else set()
    if isinstance(expression, dict):
        return set().union(*(sp.sympify(value).free_symbols for value in expression.values())) if expression else set()
    return set(sp.sympify(expression).free_symbols)


def _as_symbol_tuple(symbols):
    """Normalize one symbol or an iterable of symbols to an ordered tuple."""
    if symbols is None:
        return ()
    if isinstance(symbols, sp.Symbol):
        return (symbols,)
    return tuple(unwrap(symbol) for symbol in symbols)



def _ordered_free_symbols(expressions):
    """Collect free symbols in first-appearance order from expressions."""
    if not isinstance(expressions, (tuple, list)):
        expressions = (expressions,)
    ordered = []
    seen = set()
    for expression in expressions:
        expression = sp.sympify(unwrap(expression))
        for node in sp.preorder_traversal(expression):
            if isinstance(node, sp.Symbol) and node not in seen:
                ordered.append(node)
                seen.add(node)
    return tuple(ordered)


def _substituted_metadata(variable_order, variables, parameters, substitutions):
    """Update symbol metadata consistently with an exact substitution.

    A declared symbol replaced by a scalar is removed from metadata. If it is
    replaced by another symbolic expression, the replacement's free symbols
    inherit the original symbol's metadata category.
    """
    variable_order = tuple(variable_order)
    variables = set(variables)
    parameters = set(parameters)

    def replacements_for(symbol):
        if symbol not in substitutions:
            return (symbol,)
        replacement = sp.sympify(unwrap(substitutions[symbol]))
        return _ordered_free_symbols(replacement)

    new_variable_order = []
    for symbol in variable_order:
        if symbol in variables:
            for replacement_symbol in replacements_for(symbol):
                if replacement_symbol not in new_variable_order:
                    new_variable_order.append(replacement_symbol)

    # Preserve variables that may not have been present in the declared order.
    for symbol in sorted(variables - set(variable_order), key=lambda item: item.name):
        for replacement_symbol in replacements_for(symbol):
            if replacement_symbol not in new_variable_order:
                new_variable_order.append(replacement_symbol)

    new_variables = set(new_variable_order)
    new_parameters = set()
    for symbol in sorted(parameters, key=lambda item: item.name):
        for replacement_symbol in replacements_for(symbol):
            if replacement_symbol not in new_variables:
                new_parameters.add(replacement_symbol)

    return tuple(new_variable_order), new_variables, new_parameters


def _update_substituted_metadata(obj, substitutions):
    """Apply substitution-aware metadata updates to a symbolic wrapper."""
    variable_order, variables, parameters = _substituted_metadata(
        obj._variable_order, obj._variables, obj._parameters, substitutions
    )
    obj._variable_order = variable_order
    obj._variables = variables
    obj._parameters = parameters
    return obj


def _normalize_symbol_group(symbols, available, label):
    """Validate and normalize a user-defined variable/parameter group."""
    if symbols is None:
        return set()
    symbols = unwrap(symbols)
    if isinstance(symbols, sp.Symbol):
        symbols = [symbols]
    elif isinstance(symbols, (str, bytes)):
        raise TypeError(f"{label} must contain SymPy Symbol objects, not strings.")
    else:
        try:
            symbols = list(symbols)
        except TypeError as exc:
            raise TypeError(f"{label} must be a SymPy Symbol or an iterable of symbols.") from exc

    normalized = set()
    for symbol in symbols:
        symbol = unwrap(symbol)
        if not isinstance(symbol, sp.Symbol):
            raise TypeError(f"Every item in {label} must be a SymPy Symbol.")
        if symbol not in available:
            raise ValueError(f"{symbol} is not present in the expression.")
        normalized.add(symbol)
    return normalized


def _ordered_symbols(symbols, order):
    """Return symbols in deterministic ascending or descending name order."""
    if order not in ("ascending", "descending"):
        raise ValueError("order must be 'ascending' or 'descending'.")
    return sorted(symbols, key=lambda symbol: symbol.name, reverse=(order == "descending"))

def _get_additive_terms(expression, expand=False):
    """Return the additive terms of a scalar SymPy expression."""
    expression = sp.sympify(expression)

    if expand:
        expression = sp.expand(expression)

    return list(sp.Add.make_args(expression))

def _collect_expression(expression, symbols, order="descending", expand_first=False, **kwargs):
    """Collect an expression by several symbols, in the requested order."""
    current = sp.expand(expression) if expand_first else expression
    symbols = list(symbols)
    if order not in (None, "ascending", "descending"):
        raise ValueError("order must be None, 'ascending', or 'descending'.")
    if not symbols:
        return current
    if order is None:
        return sp.collect(current, symbols, **kwargs)
    for symbol in _ordered_symbols(symbols, order):
        current = sp.collect(current, symbol, **kwargs)
    return current



def _ordered_univariate_terms(expression, variable):
    """Return polynomial terms ordered by descending powers of *variable*."""
    try:
        polynomial = sp.Poly(expression, variable)
    except sp.PolynomialError:
        return None
    return [
        coefficient * variable**powers[0]
        for powers, coefficient in polynomial.terms()
    ]


def _join_ordered_terms(terms, printer):
    """Render ordered terms without SymPy re-sorting the sum."""
    rendered = []
    for index, term in enumerate(terms):
        negative = term.could_extract_minus_sign()
        magnitude = -term if negative else term
        piece = printer(magnitude)
        if index == 0:
            rendered.append(("-" if negative else "") + piece)
        else:
            rendered.append((" - " if negative else " + ") + piece)
    return "".join(rendered)



def _polynomial_coefficients(expression, symbols, order="descending"):
    """Extract polynomial coefficients in a deterministic monomial order."""
    if order not in ("ascending", "descending"):
        raise ValueError("order must be 'ascending' or 'descending' when extracting coefficients.")
    symbols = list(symbols)
    if not symbols:
        raise ValueError("At least one polynomial variable must be supplied.")
    try:
        polynomial = sp.Poly(expression, *symbols)
    except sp.PolynomialError as exc:
        raise sp.PolynomialError(
            f"Expression is not polynomial in the selected variable(s): {symbols}."
        ) from exc
    if len(symbols) == 1:
        coefficients = polynomial.all_coeffs()
    else:
        coefficients = [coefficient for _powers, coefficient in polynomial.terms()]
    if order == "ascending":
        coefficients.reverse()
    return coefficients

def _collection_symbols(obj, symbols=None):
    """Use declared variables by default, or all free symbols if none are declared."""
    expression = obj.expr if hasattr(obj, "expr") else obj.expressions
    available = _free_symbols(expression)
    if symbols is None:
        declared_variables = getattr(obj, "_variables", set())
        return set(declared_variables) if declared_variables else available
    return _normalize_symbol_group(symbols, available, "symbols")


def _as_column_vector(expression):
    """Convert a one-dimensional input into a SymPy column matrix."""
    expression = unwrap(expression)
    if isinstance(expression, sp.MatrixBase):
        matrix = sp.Matrix(expression)
        if matrix.cols == 1:
            return matrix
        if matrix.rows == 1:
            return matrix.T
        raise ValueError(f"A SymbolicVector must be one-dimensional; received shape {matrix.shape}.")
    if isinstance(expression, (str, bytes)) or not hasattr(expression, "__iter__"):
        raise TypeError("A SymbolicVector requires an iterable of entries.")
    try:
        values = list(expression)
        vector = sp.Matrix(values)
    except (TypeError, ValueError) as exc:
        raise TypeError("Could not convert input into a symbolic vector.") from exc
    if vector.cols != 1:
        if vector.rows == 1:
            vector = vector.T
        else:
            raise ValueError("A SymbolicVector must contain a single row or column.")
    return vector


def _wrap_matrix_result(expression, name=None, variables=None, parameters=None):
    """Wrap a SymPy matrix, preserving vector geometry and field metadata."""
    matrix = sp.Matrix(expression)
    if matrix.cols == 1:
        return SymbolicVector(
            matrix, name=name, variables=variables, parameters=parameters
        )
    return SymbolicMatrix(
        matrix, name=name, variables=variables, parameters=parameters
    )


def _vector_latex(vector):
    """Render a column vector using a parenthesized matrix environment."""
    return sp.latex(vector, mat_str="pmatrix", mat_delim=None)


def _latex_document(math_expression):
    """Wrap a LaTeX math expression in a minimal compilable document."""
    return "\n".join((
        r"\documentclass{article}",
        r"\usepackage{amsmath}",
        r"\begin{document}",
        r"\[",
        math_expression,
        r"\]",
        r"\end{document}",
        "",
    ))


def _latex_filename(obj):
    """Build a filesystem-safe .tex filename from an object's name."""
    name = getattr(obj, "name", None) or obj.__class__.__name__
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("._")
    return (safe_name or obj.__class__.__name__) + ".tex"


def _latex_math(obj):
    """Return the math fragment, respecting the object's symbolic geometry."""
    if isinstance(obj, SymbolicExpression):
        return obj.tolatex()
    if isinstance(obj.expr, sp.MatrixBase):
        if getattr(obj, "_geometry", None) == "vector":
            return _vector_latex(obj.expr)
        return sp.latex(obj.expr, mat_str="pmatrix", mat_delim=None)
    return sp.latex(obj.expr)


def _render_latex(obj, save=False, document=False):
    """Display LaTeX, optionally save it, and return the generated source."""
    expression = _latex_math(obj)
    output = _latex_document(expression) if document else expression

    if save:
        filename = _latex_filename(obj)
        Path(filename).write_text(output, encoding="utf-8")
        print(f"LaTeX saved to {filename}")

    if document:
        print(output)
    else:
        try:
            from IPython.display import Latex, display
            display(Latex(expression))
        except ImportError:
            print(expression)

    return output


def _vector_pretty(vector):
    entries = ", ".join(sp.pretty(vector[i, 0], use_unicode=True) for i in range(vector.rows))
    return f"({entries})ᵀ"


class SymbolicExpression:
    """Explicit scalar SymPy expression with variable/parameter metadata."""
    def __init__(self, expression, name=None, variables=None, parameters=None):
        expression = sp.sympify(unwrap(expression))
        if isinstance(expression, sp.MatrixBase):
            raise TypeError("SymbolicExpression represents a scalar expression, not a matrix.")
        self.expr = expression
        self.name = name
        if variables is None:
            declared_variables = ()
        elif isinstance(variables, sp.Symbol):
            declared_variables = (unwrap(variables),)
        else:
            declared_variables = tuple(unwrap(v) for v in variables)
        self._variable_order = declared_variables
        available = _free_symbols(expression)
        # Declared field arguments remain metadata even if a particular
        # explicit component no longer depends on every independent variable.
        if variables is not None:
            declared = [unwrap(v) for v in (variables if not isinstance(variables, sp.Symbol) else (variables,))]
            available.update(declared)
        if parameters is not None:
            declared = [unwrap(p) for p in (parameters if not isinstance(parameters, sp.Symbol) else (parameters,))]
            available.update(declared)
        self._variables = _normalize_symbol_group(variables, available, "variables")
        self._parameters = _normalize_symbol_group(parameters, available, "parameters")
        overlap = self._variables & self._parameters
        if overlap:
            raise ValueError(f"Symbols cannot be both variables and parameters: {overlap}.")

    def _new(self, expression):
        """Construct a new explicit scalar expression preserving metadata."""
        return SymbolicExpression(expression, name=self.name,
                                 **self._metadata_kwargs(expression))

    def _sympy_(self):
        return self.expr

    @property
    def variables(self):
        """Independent variables in their declared argument order."""
        ordered = [v for v in self._variable_order if v in self._variables]
        ordered.extend(sorted(self._variables - set(ordered), key=lambda symbol: symbol.name))
        return tuple(ordered)

    @property
    def parameters(self):
        """Symbols explicitly classified as parameters."""
        return tuple(sorted(self._parameters, key=lambda symbol: symbol.name))

    def set_variables(self, variables, classify_remaining=True):
        """Set variables and, by default, classify every other free symbol as a parameter."""
        available = _free_symbols(self.expr)
        new_variables = _normalize_symbol_group(variables, available, "variables")
        self._variables = new_variables
        supplied_order = _as_symbol_tuple(variables)
        self._variable_order = supplied_order
        if classify_remaining:
            self._parameters = available - new_variables
        else:
            self._parameters.difference_update(new_variables)
        return self

    def set_parameters(self, parameters):
        """Replace the parameter classification and remove these symbols from variables."""
        available = _free_symbols(self.expr)
        new_parameters = _normalize_symbol_group(parameters, available, "parameters")
        self._parameters = new_parameters
        self._variables.difference_update(new_parameters)
        return self

    def set_symbol_groups(self, variables=None, parameters=None):
        """Set both classifications at once; unassigned symbols remain unclassified."""
        available = _free_symbols(self.expr)
        new_variables = _normalize_symbol_group(variables, available, "variables")
        new_parameters = _normalize_symbol_group(parameters, available, "parameters")
        overlap = new_variables & new_parameters
        if overlap:
            raise ValueError(f"Symbols cannot be both variables and parameters: {overlap}.")
        self._variables, self._parameters = new_variables, new_parameters
        self._variable_order = _as_symbol_tuple(variables)
        return self

    def unclassified_symbols(self):
        """Return free symbols not explicitly classified as variables or parameters."""
        return tuple(sorted(_free_symbols(self.expr) - self._variables - self._parameters,
                            key=lambda symbol: symbol.name))

    def _metadata_kwargs(self, expression):
        """Metadata to pass to a newly constructed wrapper of the same type."""
        return {
            "variables": tuple(self._variable_order),
            "parameters": tuple(sorted(self._parameters, key=lambda x: x.name)),
        }

    def copy(self):
        return self._new(self.expr)

    def sub(self, substitutions, simultaneous=True):
        substitutions = {unwrap(k): unwrap(v) for k, v in substitutions.items()}
        result = self._new(self.expr.subs(substitutions, simultaneous=simultaneous))
        return _update_substituted_metadata(result, substitutions)

    substitute = sub

    def simplify(self, method="simplify"):
        methods = {"simplify": sp.simplify, "factor": sp.factor, "expand": sp.expand,
                   "cancel": sp.cancel, "together": sp.together}
        if method not in methods:
            raise ValueError(f"Unknown simplification method {method!r}. Choose from {tuple(methods)}.")
        return self._new(methods[method](self.expr))

    def expand(self, **kwargs):
        return self._new(sp.expand(self.expr, **kwargs))

    def factor(self):
        return self._new(sp.factor(self.expr))

    def coeffs(self, variable=None, order="descending", symbols=None):
        """Return polynomial coefficients as ``SymbolicExpression`` objects.

        For one variable, all powers are represented, including zero
        coefficients. For multiple variables, coefficients follow SymPy's
        lexicographic monomial order.
        """
        if variable is not None:
            if symbols is not None:
                raise ValueError("Pass either 'variable' or 'symbols', not both.")
            symbols = variable
        if isinstance(self.expr, sp.MatrixBase):
            raise TypeError("Coefficient extraction is available for scalar expressions only.")
        if symbols is None:
            selected = _collection_symbols(self, None)
            generators = sorted(selected, key=lambda symbol: symbol.name)
        else:
            symbols = unwrap(symbols)
            if isinstance(symbols, sp.Symbol):
                generators = [symbols]
            else:
                if isinstance(symbols, (str, bytes)):
                    raise TypeError("symbols must contain SymPy Symbol objects, not strings.")
                generators = [unwrap(symbol) for symbol in symbols]
                if any(not isinstance(symbol, sp.Symbol) for symbol in generators):
                    raise TypeError("Every item in symbols must be a SymPy Symbol.")
                if len(set(generators)) != len(generators):
                    raise ValueError("Polynomial variables must be unique.")
        available = _free_symbols(self.expr)
        missing = set(generators) - available
        if missing:
            raise ValueError(f"Polynomial variable(s) not present in the expression: {missing}.")
        coefficients = _polynomial_coefficients(self.expr, generators, order=order)
        return [SymbolicExpression(coefficient) for coefficient in coefficients]

    def collect(self, variable=None, order="descending", symbols=None,
                expand_first=False, return_coeffs=False, **kwargs):
        """Collect an expression, or explicitly return its polynomial coefficients.

        By default this returns a symbolic expression, preserving the usual
        meaning of ``collect``. Set ``return_coeffs=True`` to return ordered
        polynomial coefficients. ``order`` may be ``"descending"`` or
        ``"ascending"`` for coefficient extraction. With ``order=None``,
        ordinary ``sympy.collect`` is used and coefficient extraction is not
        available. If no symbols are supplied, declared variables are used,
        or all free symbols when no variables have been declared.
        """
        if variable is not None:
            if symbols is not None:
                raise ValueError("Pass either 'variable' or 'symbols', not both.")
            symbols = variable
        if return_coeffs:
            if order is None:
                raise ValueError("return_coeffs=True requires order='ascending' or 'descending'.")
            return self.coeffs(order=order, symbols=symbols)
        selected = _collection_symbols(self, symbols)
        result = _collect_expression(
            self.expr, selected, order=order,
            expand_first=expand_first, **kwargs
        )
        wrapped_result = self._new(result)
        display_variable = unwrap(variable) if variable is not None else None
        if isinstance(display_variable, sp.Symbol) and isinstance(wrapped_result, SymbolicExpression):
            wrapped_result._display_variable = display_variable
        return wrapped_result

    def get_terms(self, expand=False):
        """Return the additive terms as SymbolicExpression objects."""
        terms = _get_additive_terms(self.expr, expand=expand)
        return [self._new(term) for term in terms]

    def display(self, use_latex=False):
        if self.name:
            print(f"\n{self.name}\n{'=' * len(self.name)}")
        print(self.tolatex() if use_latex else self._pretty())
        return self

    def _pretty(self):
        variable = getattr(self, "_display_variable", None)
        if variable is not None:
            terms = _ordered_univariate_terms(self.expr, variable)
            if terms is not None:
                return _join_ordered_terms(terms, sp.sstr)
        return sp.pretty(self.expr, use_unicode=True)

    def tolatex(self):
        variable = getattr(self, "_display_variable", None)
        if variable is not None:
            terms = _ordered_univariate_terms(self.expr, variable)
            if terms is not None:
                return _join_ordered_terms(terms, sp.latex)
        return sp.latex(self.expr)

    def latex(self, save=False, document=False):
        """Display LaTeX; optionally save a .tex fragment or full document.

        Parameters
        ----------
        save : bool, default=False
            Save the generated LaTeX in the current working directory. The
            filename is based on ``self.name``.
        document : bool, default=False
            Wrap the expression in a minimal compilable LaTeX document.

        Returns
        -------
        str
            The LaTeX source that was displayed (and optionally saved).
        """
        return _render_latex(self, save=save, document=document)

    def tonumpy(self, variables=None, modules="numpy"):
        if variables is None:
            variables = sorted(self.expr.free_symbols, key=lambda symbol: symbol.name)
        else:
            variables = tuple(unwrap(variable) for variable in variables)
        return sp.lambdify(tuple(variables), self.expr, modules=modules)

    @property
    def symbols(self):
        return _free_symbols(self.expr)

    def __repr__(self):
        return f"{self.__class__.__name__}({self.expr})"


    def __add__(self, other): return self._new(self.expr + unwrap(other))
    def __radd__(self, other): return self.__add__(other)
    def __sub__(self, other): return self._new(self.expr - unwrap(other))
    def __rsub__(self, other): return self._new(unwrap(other) - self.expr)
    def __mul__(self, other):
        result = self.expr * unwrap(other)
        return (
            _wrap_matrix_result(
                result,
                variables=self.variables,
                parameters=self.parameters,
            )
            if isinstance(result, sp.MatrixBase)
            else self._new(result)
        )
    def __rmul__(self, other): return self.__mul__(other)
    def __truediv__(self, other): return self._new(self.expr / unwrap(other))
    def __rtruediv__(self, other): return self._new(unwrap(other) / self.expr)
    def __pow__(self, power): return self._new(self.expr ** unwrap(power))
    def __neg__(self): return self._new(-self.expr)

    def series(self, variable, point=0, order=6, simplify=False):
        variable, point = unwrap(variable), unwrap(point)
        if not isinstance(variable, sp.Symbol):
            raise TypeError("variable must be a SymPy Symbol.")
        if not isinstance(order, int) or isinstance(order, bool) or order < 1:
            raise ValueError("order must be a positive integer.")
        if point == sp.oo:
            raw = sp.series(self.expr, variable, sp.oo, order).removeO().expand()
            result, coefficient_expression, expansion_variable = raw, raw, variable
        else:
            point = sp.sympify(point)
            local = sp.Dummy("t")
            local_series = sp.series(self.expr.subs(variable, point + local), local, 0, order).removeO().expand()
            result = local_series.subs(local, variable - point).expand()
            coefficient_expression, expansion_variable = local_series, local
        if simplify:
            result = sp.simplify(result)
        coefficients = {}
        for term in sp.Add.make_args(coefficient_expression):
            coefficient, power = term.as_coeff_exponent(expansion_variable)
            if not power.is_Rational:
                raise ValueError("Series terms must have rational powers of the expansion variable.")
            power = int(power) if power.is_Integer else sp.Rational(power)
            coefficients[power] = coefficients.get(power, sp.S.Zero) + coefficient
        coefficients = {p: c for p, c in coefficients.items() if c != 0}
        return SeriesResult(result, coefficients, variable, point, order)

class _FieldBase:
    """Geometry-preserving container for abstract fields and explicit entries.

    A field stores a SymPy scalar or matrix expression. Its geometry is fixed by
    its concrete subclass; substitution changes entries, never the outer type.
    """
    _geometry = None

    def __init__(self, expression, name=None, variables=None, parameters=None):
        expression = unwrap(expression)
        if self._geometry == "scalar":
            expression = sp.sympify(expression)
            if isinstance(expression, sp.MatrixBase):
                raise TypeError("A SymbolicScalar must contain a scalar expression.")
        elif self._geometry == "vector":
            expression = _as_column_vector(expression)
        elif self._geometry == "matrix":
            if not isinstance(expression, sp.MatrixBase):
                expression = sp.Matrix(expression)
            else:
                expression = sp.Matrix(expression)
        self.expr = expression
        self.name = name
        self._variable_order = _as_symbol_tuple(variables)
        available = _free_symbols(expression)
        # Keep declared independent variables even when a component does not
        # explicitly depend on all of them after substitution.
        if variables is not None:
            declared = (variables,) if isinstance(variables, sp.Symbol) else tuple(variables)
            available.update(unwrap(v) for v in declared)
        if parameters is not None:
            declared = (parameters,) if isinstance(parameters, sp.Symbol) else tuple(parameters)
            available.update(unwrap(p) for p in declared)
        self._variables = _normalize_symbol_group(variables, available, "variables")
        self._parameters = _normalize_symbol_group(parameters, available, "parameters")
        overlap = self._variables & self._parameters
        if overlap:
            raise ValueError(f"Symbols cannot be both variables and parameters: {overlap}.")

    @property
    def variables(self):
        ordered = [v for v in self._variable_order if v in self._variables]
        ordered.extend(sorted(self._variables - set(ordered), key=lambda x: x.name))
        return tuple(ordered)

    @property
    def parameters(self):
        return tuple(sorted(self._parameters, key=lambda x: x.name))

    @property
    def symbols(self):
        return _free_symbols(self.expr)

    def _metadata_kwargs(self, expression=None, other=None):
        variables = list(self._variable_order)
        parameters = list(self._parameters)
        if isinstance(other, _FieldBase):
            variables.extend(v for v in other._variable_order if v not in variables)
            parameters.extend(p for p in other._parameters if p not in parameters)
        elif isinstance(other, SymbolicExpression):
            variables.extend(v for v in sorted(other._variables, key=lambda x: x.name) if v not in variables)
            parameters.extend(p for p in other._parameters if p not in parameters)
        overlap = set(variables) & set(parameters)
        parameters = [p for p in parameters if p not in overlap]
        return {"variables": tuple(variables), "parameters": tuple(parameters)}

    def _new(self, expression, other=None):
        return self.__class__(expression, name=self.name,
                              **self._metadata_kwargs(expression, other))

    def copy(self):
        return self._new(self.expr)

    def __call__(self, *arguments):
        """Return an independent instance of this field at new arguments.

        The arguments replace the field's declared variables exactly, including
        when an argument is a composite expression such as ``t - s``. The
        returned object's variable metadata contains the free symbols appearing
        in those arguments, in first-appearance order. Existing parameters
        remain parameters unless they are explicitly used as arguments.
        """
        if len(arguments) != len(self._variable_order):
            raise TypeError(
                f"{self.__class__.__name__} expects {len(self._variable_order)} "
                f"arguments, received {len(arguments)}."
            )

        arguments = tuple(sp.sympify(unwrap(arg)) for arg in arguments)
        replacements = dict(zip(self._variable_order, arguments))

        if isinstance(self.expr, sp.MatrixBase):
            result = self.expr.applyfunc(lambda entry: entry.xreplace(replacements))
        else:
            result = self.expr.xreplace(replacements)

        # Composite arguments can introduce additional symbols. Preserve all
        # of them: e.g. G(k, t-s) has variables (k, t, s), not just (k,).
        argument_symbols = _ordered_free_symbols(arguments)
        new_variables = tuple(argument_symbols)
        new_parameters = tuple(
            parameter for parameter in self._parameters
            if parameter not in set(new_variables)
        )

        return self.__class__(
            result,
            name=self.name,
            variables=new_variables,
            parameters=new_parameters,
        )


    def sub(self, substitutions, simultaneous=True):
        """Substitute symbols/components and update the associated metadata."""
        mapping = {unwrap(key): unwrap(value) for key, value in substitutions.items()}
        if isinstance(self.expr, sp.MatrixBase):
            result_expression = self.expr.applyfunc(lambda entry: entry.xreplace(mapping))
        else:
            result_expression = self.expr.xreplace(mapping)
        result = self._new(result_expression)
        return _update_substituted_metadata(result, mapping)

    def substitute(self, substitutions):
        """Alias for exact component substitution via :meth:`sub`."""
        return self.sub(substitutions)

    def with_variables(self, *variables):
        """Return the same field with every applied undefined function re-argued."""
        if len(variables) == 1 and not isinstance(variables[0], sp.Symbol):
            variables = tuple(variables[0])
        variables = tuple(unwrap(v) for v in variables)
        if any(not isinstance(v, sp.Symbol) for v in variables):
            raise TypeError("with_variables expects SymPy Symbol objects.")
        old_variables = self._variable_order
        if len(old_variables) != len(variables):
            raise ValueError(
                f"This field has {len(old_variables)} independent variables; "
                f"received {len(variables)} replacements."
            )
        replacements = {}
        expressions = list(self.expr) if isinstance(self.expr, sp.MatrixBase) else [self.expr]
        for expression in expressions:
            for function_call in expression.atoms(sp.core.function.AppliedUndef):
                if len(function_call.args) == len(old_variables):
                    replacements[function_call] = function_call.func(*variables)
        if isinstance(self.expr, sp.MatrixBase):
            result = self.expr.applyfunc(lambda entry: entry.xreplace(replacements))
        else:
            result = self.expr.xreplace(replacements)
        return self.__class__(result, name=self.name, variables=variables,
                              parameters=self._parameters)

    def simplify(self, method="simplify"):
        methods = {"simplify": sp.simplify, "factor": sp.factor,
                   "expand": sp.expand, "cancel": sp.cancel,
                   "together": sp.together}
        if method not in methods:
            raise ValueError(f"Unknown simplification method {method!r}.")
        return self._new(
            self.expr.applyfunc(methods[method]) if isinstance(self.expr, sp.MatrixBase)
            else methods[method](self.expr)
        )

    def expand(self, **kwargs):
        if isinstance(self.expr, sp.MatrixBase):
            return self._new(self.expr.applyfunc(lambda x: sp.expand(x, **kwargs)))
        return self._new(sp.expand(self.expr, **kwargs))

    def factor(self):
        if isinstance(self.expr, sp.MatrixBase):
            return self._new(self.expr.applyfunc(sp.factor))
        return self._new(sp.factor(self.expr))

    def collect(self, variable=None, order="descending", symbols=None,
                expand_first=False, return_coeffs=False, **kwargs):
        if return_coeffs:
            raise TypeError("return_coeffs=True is available on scalar SymbolicExpression objects.")
        if variable is not None:
            if symbols is not None:
                raise ValueError("Pass either 'variable' or 'symbols', not both.")
            symbols = variable
        selected = _collection_symbols(self, symbols)
        if isinstance(self.expr, sp.MatrixBase):
            result = self.expr.applyfunc(
                lambda x: _collect_expression(x, selected, order, expand_first, **kwargs)
            )
        else:
            result = _collect_expression(self.expr, selected, order, expand_first, **kwargs)
        return self._new(result)

    def get_terms(self, expand=False):
        """Return additive terms, preserving the field geometry."""
        if isinstance(self.expr, sp.MatrixBase):
            return [
                self._new(
                    self.expr.applyfunc(
                        lambda entry: term
                    )
                )
                for term in []
            ]

        terms = _get_additive_terms(self.expr, expand=expand)
        return [self._new(term) for term in terms]

    def display(self, use_latex=False):
        """Print the symbolic expression using its geometry-aware renderer."""
        if self.name:
            print(f"\n{self.name}\n{'=' * len(self.name)}")

        renderer = getattr(self, "tolatex" if use_latex else "_pretty", None)
        if callable(renderer):
            rendered = renderer()
        elif use_latex:
            rendered = sp.latex(self.expr)
        else:
            rendered = sp.pretty(self.expr, use_unicode=True)
        print(rendered)
        return self

    def latex(self, save=False, document=False):
        """Display LaTeX; optionally save a .tex fragment or full document.

        Vectors and matrices are rendered with a ``pmatrix`` environment.
        The returned string is the LaTeX source that was displayed and, when
        requested, written to disk.
        """
        return _render_latex(self, save=save, document=document)

    def tonumpy(self, variables=None, modules="numpy"):
        if variables is None:
            variables = sorted(self.symbols, key=lambda x: x.name)
        else:
            variables = tuple(unwrap(v) for v in variables)
        function = sp.lambdify(tuple(variables), self.expr, modules=modules)
        if isinstance(self.expr, sp.MatrixBase):
            return lambda *args: np.asarray(function(*args), dtype=complex)
        return function

    def __repr__(self):
        return f"{self.__class__.__name__}({self.expr})"


def _wrap_scalar_entry(expression, name=None, variables=None, parameters=None):
    """Wrap an entry as a field scalar if it contains undefined functions,
    otherwise as an explicit scalar expression.
    """
    expression = sp.sympify(unwrap(expression))
    if expression.atoms(sp.core.function.AppliedUndef):
        return SymbolicScalar(expression, name=name, variables=variables, parameters=parameters)
    return SymbolicExpression(expression, name=name, variables=variables, parameters=parameters)


def _rebind_entries(entries, variables):
    """Preserve undefined-function names while replacing their argument list."""
    variables = tuple(unwrap(v) for v in variables)
    result = []
    for entry in entries:
        expression = sp.sympify(unwrap(entry))
        replacements = {}
        for call in expression.atoms(sp.core.function.AppliedUndef):
            if len(call.args) == len(variables):
                replacements[call] = call.func(*variables)
        result.append(expression.xreplace(replacements))
    return result


class SymbolicScalar(_FieldBase):
    """Scalar field, abstract before substitution and explicit afterwards."""
    _geometry = "scalar"

    def __init__(self, expression, *args, name=None, variables=None, parameters=None):
        if isinstance(expression, str):
            if variables is None:
                variables = args
            elif args:
                raise TypeError("Specify variables either positionally or with variables=, not both.")
            expression = sp.Function(expression)(*_as_symbol_tuple(variables))
            name = name or str(expression.func)
        elif args:
            raise TypeError("Positional arguments after an explicit scalar expression are not supported.")
        super().__init__(expression, name=name, variables=variables, parameters=parameters)

    def series(self, variable, point=0, order=6, simplify=False):
        return SymbolicExpression(self.expr, name=self.name,
                                  variables=self.variables, parameters=self.parameters).series(
                                      variable, point, order, simplify
                                  )

    def __add__(self, other):
        other_expr = unwrap(other)
        if isinstance(other_expr, sp.MatrixBase):
            return NotImplemented
        return self._new(self.expr + other_expr, other if isinstance(other, (_FieldBase, SymbolicExpression)) else None)
    __radd__ = __add__

    def __sub__(self, other):
        return self._new(self.expr - unwrap(other), other if isinstance(other, (_FieldBase, SymbolicExpression)) else None)

    def __rsub__(self, other):
        return self._new(unwrap(other) - self.expr, other if isinstance(other, (_FieldBase, SymbolicExpression)) else None)

    def __mul__(self, other):
        other_expr = unwrap(other)
        if isinstance(other_expr, sp.MatrixBase):
            metadata = self._metadata_kwargs(
                other=other if isinstance(other, (_FieldBase, SymbolicExpression)) else None
            )
            return _wrap_matrix_result(other_expr * self.expr, **metadata)
        return self._new(self.expr * other_expr, other if isinstance(other, (_FieldBase, SymbolicExpression)) else None)
    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._new(self.expr / unwrap(other))

    def __pow__(self, power):
        return self._new(self.expr ** unwrap(power))

    def __neg__(self):
        return self._new(-self.expr)


class SymbolicVector(_FieldBase):
    """Column-vector field with geometry preserved through substitution."""
    _geometry = "vector"

    def __init__(self, expression, *args, name=None, variables=None, parameters=None,
                 dim=None, entries=None):
        if isinstance(expression, str):
            name = name or expression
            if entries is not None:
                values = list(entries)
                if variables is None:
                    variables = args
                values = _rebind_entries(values, _as_symbol_tuple(variables))
            else:
                if variables is None:
                    variables = args
                if dim is None:
                    raise TypeError("A generated SymbolicVector requires dim=.")
                variables = _as_symbol_tuple(variables)
                values = [sp.Function(f"{name}_{i}")(*variables) for i in range(dim)]
            expression = sp.Matrix(values)
        elif args:
            raise TypeError("Unexpected positional arguments after vector expression.")
        super().__init__(expression, name=name, variables=variables, parameters=parameters)
        if self.expr.rows == 0:
            raise ValueError("A SymbolicVector cannot be empty.")

    @property
    def shape(self): return self.expr.shape
    @property
    def size(self): return self.expr.rows

    @property
    def dimension(self):
        """Number of components in the column vector."""
        return self.size

    def __len__(self): return self.size

    @property
    def entries(self):
        return tuple(self[i] for i in range(self.size))

    def __iter__(self):
        for i in range(self.size):
            yield self[i]

    def component(self, index):
        """Return one component as a callable SymbolicScalar field."""
        return self[index]

    def __getitem__(self, index):
        if isinstance(index, tuple):
            if len(index) != 2 or index[1] not in (0, -1):
                raise IndexError("A SymbolicVector has one column.")
            index = index[0]
        value = self.expr[index, 0]
        return _wrap_scalar_entry(
            value, name=f"{self.name}_{index}" if self.name else None,
            variables=self.variables, parameters=self.parameters
        )

    @property
    def T(self): return SymbolicMatrix(self.expr.T, name=self.name,
                                        variables=self.variables, parameters=self.parameters)
    @property
    def H(self): return SymbolicMatrix(self.expr.conjugate().T, name=self.name,
                                        variables=self.variables, parameters=self.parameters)

    def __add__(self, other):
        other_expr = unwrap(other)
        if not isinstance(other_expr, sp.MatrixBase): return NotImplemented
        if other_expr.shape != self.shape:
            raise ValueError(f"Vector dimensions do not match: {self.shape} and {other_expr.shape}.")
        return self._new(self.expr + other_expr, other if isinstance(other, (_FieldBase, SymbolicExpression)) else None)
    __radd__ = __add__

    def __sub__(self, other):
        other_expr = unwrap(other)
        if not isinstance(other_expr, sp.MatrixBase): return NotImplemented
        if other_expr.shape != self.shape:
            raise ValueError(f"Vector dimensions do not match: {self.shape} and {other_expr.shape}.")
        return self._new(self.expr - other_expr, other if isinstance(other, (_FieldBase, SymbolicExpression)) else None)

    def __rsub__(self, other):
        other_expr = unwrap(other)
        if not isinstance(other_expr, sp.MatrixBase): return NotImplemented
        if other_expr.shape != self.shape:
            raise ValueError(f"Vector dimensions do not match: {self.shape} and {other_expr.shape}.")
        return self._new(other_expr - self.expr, other if isinstance(other, (_FieldBase, SymbolicExpression)) else None)

    def __mul__(self, other):
        other_expr = unwrap(other)
        if isinstance(other_expr, sp.MatrixBase):
            if other_expr.cols == 1:
                raise TypeError("Use dot() or outer() for vector-vector operations.")
            if other_expr.rows != self.size:
                raise ValueError("Incompatible vector-matrix dimensions.")
            metadata = self._metadata_kwargs(
                other=other if isinstance(other, (_FieldBase, SymbolicExpression)) else None
            )
            return SymbolicVector((self.expr.T * other_expr).T, **metadata)
        return self._new(self.expr * other_expr, other if isinstance(other, (_FieldBase, SymbolicExpression)) else None)
    __rmul__ = __mul__

    def __truediv__(self, scalar):
        scalar = unwrap(scalar)
        if isinstance(scalar, sp.MatrixBase):
            raise TypeError("A vector can only be divided by a scalar.")
        return self._new(self.expr / scalar)

    def __neg__(self): return self._new(-self.expr)

    def dot(self, other):
        other_expr = _as_column_vector(other)
        if other_expr.shape != self.shape:
            raise ValueError("Vector dimensions do not match.")
        metadata = self._metadata_kwargs(
            other=other if isinstance(other, (_FieldBase, SymbolicExpression)) else None
        )
        return _wrap_scalar_entry(
            (self.expr.T * other_expr)[0], name="Dot product", **metadata
        )

    def inner(self, other):
        other_expr = _as_column_vector(other)
        if other_expr.shape != self.shape:
            raise ValueError("Vector dimensions do not match.")
        metadata = self._metadata_kwargs(
            other=other if isinstance(other, (_FieldBase, SymbolicExpression)) else None
        )
        return _wrap_scalar_entry(
            (self.expr.conjugate().T * other_expr)[0],
            name="Inner product", **metadata
        )

    def outer(self, other):
        other_expr = _as_column_vector(other)
        metadata = self._metadata_kwargs(
            other=other if isinstance(other, (_FieldBase, SymbolicExpression)) else None
        )
        return SymbolicMatrix(
            self.expr * other_expr.T, name="Outer product", **metadata
        )

    def cross(self, other):
        other_expr = _as_column_vector(other)
        if self.size != 3 or other_expr.rows != 3:
            raise ValueError("The cross product is defined only for two 3-dimensional vectors.")
        metadata = self._metadata_kwargs(
            other=other if isinstance(other, (_FieldBase, SymbolicExpression)) else None
        )
        return SymbolicVector(
            self.expr.cross(other_expr), name="Cross product", **metadata
        )

    def norm(self): return _wrap_scalar_entry(sp.sqrt(self.inner(self).expr), name="Norm",
                                              variables=self.variables, parameters=self.parameters)
    def normalized(self): return self / self.norm().expr
    def normalize(self): return self.normalized()
    def _pretty(self): return _vector_pretty(self.expr)
    def tolatex(self): return _vector_latex(self.expr)


class SymbolicMatrix(_FieldBase):
    """Matrix field; entries may be abstract functions or explicit expressions."""
    _geometry = "matrix"

    def __init__(self, expression, *args, name=None, variables=None, parameters=None,
                 rows=None, cols=None, entries=None):
        if isinstance(expression, str):
            name = name or expression
            if entries is None and args and isinstance(args[0], (list, tuple, sp.MatrixBase)):
                entries, args = args[0], args[1:]
            if rows is None and cols is None and len(args) >= 2 and all(
                isinstance(x, (int, np.integer)) for x in args[:2]
            ):
                rows, cols, args = int(args[0]), int(args[1]), args[2:]
            if variables is None:
                variables = args
            if entries is not None:
                matrix = sp.Matrix(unwrap(entries))
                if rows is not None and matrix.rows != rows:
                    raise ValueError("The supplied entries do not match rows.")
                if cols is not None and matrix.cols != cols:
                    raise ValueError("The supplied entries do not match cols.")
                values = _rebind_entries(list(matrix), _as_symbol_tuple(variables))
                expression = sp.Matrix(matrix.rows, matrix.cols, values)
            else:
                if rows is None or cols is None:
                    raise TypeError("A generated SymbolicMatrix requires rows= and cols=.")
                variables = _as_symbol_tuple(variables)
                expression = sp.Matrix(rows, cols, lambda i, j:
                    sp.Function(f"{name}_{i}{j}")(*variables))
        elif args:
            raise TypeError("Unexpected positional arguments after matrix expression.")
        super().__init__(expression, name=name, variables=variables, parameters=parameters)

    @property
    def shape(self): return self.expr.shape
    @property
    def entries(self):
        return tuple(tuple(self[i, j] for j in range(self.expr.cols))
                     for i in range(self.expr.rows))
    @property
    def T(self): return self._new(self.expr.T)
    @property
    def H(self): return self._new(self.expr.conjugate().T)
    @property
    def det(self):
        if self.expr.rows != self.expr.cols:
            raise ValueError("Determinant is defined only for square matrices.")
        return _wrap_scalar_entry(self.expr.det(), name="Determinant",
                                  variables=self.variables, parameters=self.parameters)
    @property
    def inv(self):
        if self.expr.rows != self.expr.cols:
            raise ValueError("Inverse is defined only for square matrices.")
        return self._new(self.expr.inv())
    @property
    def trace(self):
        if self.expr.rows != self.expr.cols:
            raise ValueError("Trace is defined only for square matrices.")
        return _wrap_scalar_entry(sp.trace(self.expr), name="Trace",
                                  variables=self.variables, parameters=self.parameters)
    def component(self, i, j):
        """Return one matrix component as a callable SymbolicScalar field."""
        return self[i, j]

    def element(self, i, j): return self[i, j]
    def __getitem__(self, key):
        value = self.expr[key]
        if isinstance(value, sp.MatrixBase):
            return _wrap_matrix_result(
                value, variables=self.variables, parameters=self.parameters
            )
        return _wrap_scalar_entry(value, variables=self.variables, parameters=self.parameters)
    def __setitem__(self, key, value):
        self.expr[key] = unwrap(value)

    def __add__(self, other):
        other_expr = unwrap(other)
        if not isinstance(other_expr, sp.MatrixBase): return NotImplemented
        if other_expr.shape != self.shape:
            raise ValueError(f"Matrix dimensions do not match: {self.shape} and {other_expr.shape}.")
        return self._new(self.expr + other_expr, other if isinstance(other, (_FieldBase, SymbolicExpression)) else None)
    __radd__ = __add__

    def __sub__(self, other):
        other_expr = unwrap(other)
        if not isinstance(other_expr, sp.MatrixBase): return NotImplemented
        if other_expr.shape != self.shape:
            raise ValueError(f"Matrix dimensions do not match: {self.shape} and {other_expr.shape}.")
        return self._new(self.expr - other_expr, other if isinstance(other, (_FieldBase, SymbolicExpression)) else None)

    def __rsub__(self, other):
        other_expr = unwrap(other)
        if not isinstance(other_expr, sp.MatrixBase): return NotImplemented
        if other_expr.shape != self.shape:
            raise ValueError(f"Matrix dimensions do not match: {self.shape} and {other_expr.shape}.")
        return self._new(other_expr - self.expr, other if isinstance(other, (_FieldBase, SymbolicExpression)) else None)

    def __mul__(self, other):
        other_expr = unwrap(other)
        if isinstance(other_expr, sp.MatrixBase):
            if self.expr.cols != other_expr.rows:
                raise ValueError("Incompatible matrix dimensions.")
            result = self.expr * other_expr
            other_field = other if isinstance(other, (_FieldBase, SymbolicExpression)) else None

            # Preserve a physics-specific square-matrix subclass when the
            # product has the same square geometry as the left operand.
            # Matrix-vector products and geometry-changing products retain the
            # generic vector/matrix wrappers instead.
            if result.shape == self.shape and result.rows == result.cols:
                return self._new(result, other_field)

            metadata = self._metadata_kwargs(other=other_field)
            if result.cols == 1:
                return SymbolicVector(result, **metadata)
            return SymbolicMatrix(result, **metadata)
        return self._new(self.expr * other_expr, other if isinstance(other, (_FieldBase, SymbolicExpression)) else None)

    def __rmul__(self, other):
        other_expr = unwrap(other)
        if isinstance(other_expr, sp.MatrixBase):
            if other_expr.cols != self.expr.rows:
                raise ValueError("Incompatible matrix dimensions.")
            result = other_expr * self.expr
            metadata = self._metadata_kwargs(
                other=other if isinstance(other, (_FieldBase, SymbolicExpression)) else None
            )
            return _wrap_matrix_result(result, **metadata)
        return self._new(other_expr * self.expr)

    def __matmul__(self, other): return self.__mul__(other)
    def __rmatmul__(self, other): return self.__rmul__(other)
    def __truediv__(self, scalar):
        scalar = unwrap(scalar)
        if isinstance(scalar, sp.MatrixBase):
            raise TypeError("A matrix can only be divided by a scalar.")
        return self._new(self.expr / scalar)
    def __neg__(self): return self._new(-self.expr)
    @property
    def rank(self): return self.expr.rank()
    def nullspace(self):
        return [SymbolicVector(v, variables=self.variables, parameters=self.parameters)
                for v in self.expr.nullspace()]
    def eigenvals(self): raise NotImplementedError("Eigenvalue support is reserved for a future implementation.")
    def eigenvects(self): raise NotImplementedError("Eigenvector support is reserved for a future implementation.")
    def diagonalize(self): raise NotImplementedError("Matrix diagonalization is reserved for a future implementation.")
    def diagonal(self):
        return SymbolicSet({i: self.expr[i, i] for i in range(min(self.shape))},
                           name="Diagonal", variables=self.variables,
                           parameters=self.parameters)
    def _pretty(self): return sp.pretty(self.expr, use_unicode=True)
    def tolatex(self): return sp.latex(self.expr, mat_str="pmatrix", mat_delim=None)


class SymbolicSet:
    """Heterogeneous, geometry-preserving collection of symbolic fields."""
    def __init__(self, expressions, name=None, variables=None, parameters=None):
        self.expressions = {}
        for key, value in expressions.items():
            if isinstance(value, (_FieldBase, SymbolicExpression, SymbolicSet)):
                self.expressions[key] = value
            elif isinstance(value, sp.MatrixBase):
                self.expressions[key] = SymbolicVector(value) if value.cols == 1 else SymbolicMatrix(value)
            elif sp.sympify(value).atoms(sp.core.function.AppliedUndef):
                self.expressions[key] = SymbolicScalar(value)
            else:
                self.expressions[key] = SymbolicExpression(value)
        self.name = name
        available = self.symbols
        inferred_variables = []
        inferred_parameters = []
        for value in self.expressions.values():
            for variable in getattr(value, "variables", ()):
                if variable not in inferred_variables:
                    inferred_variables.append(variable)
            for parameter in getattr(value, "parameters", ()):
                if parameter not in inferred_parameters:
                    inferred_parameters.append(parameter)
        if variables is None:
            variables = tuple(inferred_variables)
        if parameters is None:
            parameters = tuple(p for p in inferred_parameters if p not in _as_symbol_tuple(variables))
        available.update(_as_symbol_tuple(variables))
        available.update(_as_symbol_tuple(parameters))
        self._variables = _normalize_symbol_group(variables, available, "variables")
        self._parameters = _normalize_symbol_group(parameters, available, "parameters")
        self._variable_order = _as_symbol_tuple(variables)
        overlap = self._variables & self._parameters
        if overlap:
            raise ValueError(f"Symbols cannot be both variables and parameters: {overlap}.")

    @property
    def expr(self): return self.expressions
    @property
    def symbols(self):
        result = set()
        for value in self.expressions.values():
            result.update(value.symbols if hasattr(value, "symbols") else _free_symbols(value.expr))
        return result
    @property
    def variables(self): return self._variable_order
    @property
    def parameters(self): return tuple(sorted(self._parameters, key=lambda x: x.name))
    def __getitem__(self, key): return self.expressions[key]
    def __iter__(self): return iter(self.expressions)
    def __len__(self): return len(self.expressions)
    def keys(self): return self.expressions.keys()
    def values(self): return self.expressions.values()
    def items(self): return self.expressions.items()

    def _new(self, expressions, other=None):
        variables = list(self._variable_order)
        parameters = list(self._parameters)
        if isinstance(other, SymbolicSet):
            variables.extend(v for v in other._variable_order if v not in variables)
            parameters.extend(p for p in other._parameters if p not in parameters)
        overlap = set(variables) & set(parameters)
        parameters = [p for p in parameters if p not in overlap]
        return SymbolicSet(expressions, name=self.name,
                           variables=tuple(variables), parameters=tuple(parameters))

    def sub(self, substitutions, simultaneous=True):
        mapping = {unwrap(key): unwrap(value) for key, value in substitutions.items()}
        result = {}
        for key, value in self.expressions.items():
            if hasattr(value, "sub"):
                result[key] = value.sub(mapping, simultaneous=simultaneous)
            else:
                result[key] = value
        updated = self._new(result)
        return _update_substituted_metadata(updated, mapping)

    substitute = sub

    def with_variables(self, *variables):
        return self._new({
            key: value.with_variables(*variables) if hasattr(value, "with_variables") else value
            for key, value in self.expressions.items()
        })

    def _binary(self, other, operation):
        if isinstance(other, SymbolicSet):
            if self.expressions.keys() != other.expressions.keys():
                raise ValueError("SymbolicSet operations require identical keys.")
            return self._new({k: operation(v, other.expressions[k])
                              for k, v in self.expressions.items()}, other=other)
        return self._new({k: operation(v, other) for k, v in self.expressions.items()})

    def __add__(self, other): return self._binary(other, lambda a, b: a + b)
    __radd__ = __add__
    def __sub__(self, other): return self._binary(other, lambda a, b: a - b)
    def __mul__(self, other): return self._binary(other, lambda a, b: a * b)
    __rmul__ = __mul__
    def __truediv__(self, other): return self._binary(other, lambda a, b: a / b)
    def __neg__(self): return self._new({k: -v for k, v in self.expressions.items()})

    def simplify(self, method="simplify"):
        return self._new({k: v.simplify(method) if hasattr(v, "simplify") else v
                          for k, v in self.expressions.items()})

    def collect(self, variable=None, order="descending", symbols=None,
                expand_first=False, return_coeffs=False, **kwargs):
        if return_coeffs:
            return {k: v.collect(variable=variable, order=order, symbols=symbols,
                                 expand_first=expand_first, return_coeffs=True, **kwargs)
                    for k, v in self.expressions.items()}
        return self._new({k: v.collect(variable=variable, order=order, symbols=symbols,
                                       expand_first=expand_first, **kwargs)
                          if hasattr(v, "collect") else v
                          for k, v in self.expressions.items()})

    def group_by(self, variable, expand_first=True, **kwargs):
        """Collect stored expressions by powers of ``variable``.

        Entries that do not contain the requested variable are left
        unchanged. Collection keys, wrapper types, and metadata are retained.
        """
        selected = _as_symbol_tuple(variable)
        if not selected or any(not isinstance(item, sp.Symbol) for item in selected):
            raise TypeError("variable must be a SymPy Symbol or an iterable of symbols.")

        result = {}
        for key, value in self.expressions.items():
            available = getattr(value, "symbols", _free_symbols(value.expr))
            if not set(selected).intersection(available):
                result[key] = value
            elif hasattr(value, "collect"):
                result[key] = value.collect(
                    variable=variable,
                    expand_first=expand_first,
                    **kwargs,
                )
            else:
                result[key] = value
        return self._new(result)

    def display(self, use_latex=False):
        """Display each stored object with its scalar/vector/matrix geometry."""
        if self.name:
            print(f"\n{self.name}\n{'=' * len(self.name)}")
        for key, value in self.expressions.items():
            if hasattr(value, "tolatex") and hasattr(value, "_pretty"):
                rendered = value.tolatex() if use_latex else value._pretty()
            else:
                expression = value.expr if hasattr(value, "expr") else value
                rendered = sp.latex(expression) if use_latex else sp.pretty(
                    expression, use_unicode=True
                )
            print(f"\n{key}:\n{rendered}")
        return self

    def tolatex(self):
        return {k: sp.latex(v.expr if hasattr(v, "expr") else v)
                for k, v in self.expressions.items()}

    def tonumpy(self, variables=None, modules="numpy"):
        return {k: v.tonumpy(variables, modules) for k, v in self.expressions.items()}

    def __repr__(self): return f"SymbolicSet({self.expressions})"


class SeriesResult:
    """Container for a symbolic series and its scalar coefficients."""
    def __init__(self, expanded, coefficients, variable, point, order):
        self.expanded = SymbolicExpression(expanded, name="Series expansion")
        self.coefficients = SymbolicSet(coefficients, name="Series coefficients")
        self.variable, self.point, self.order = variable, point, order
    def display(self):
        print("\nSERIES EXPANSION\n" + "=" * 50)
        self.expanded.display()
        print("\nCOEFFICIENTS\n" + "=" * 50)
        self.coefficients.display()
        return self
