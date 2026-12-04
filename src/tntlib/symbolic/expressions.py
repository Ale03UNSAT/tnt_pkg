"""Generic symbolic objects and wrappers used throughout ``tntlib.symbolic``.

This module deliberately contains no physics-specific objects or solvers.
Dependencies: numpy, sympy
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
import sympy as sp

def unwrap(value):
    """Return the underlying SymPy object if *value* is a TNT wrapper."""
    return value.expr if isinstance(value, SymbolicObject) else value


_unwrap = unwrap


def _free_symbols(expression):
    """Return all free symbols contained in a scalar or matrix expression."""
    expression = unwrap(expression)
    if isinstance(expression, sp.MatrixBase):
        return set().union(*(entry.free_symbols for entry in expression)) if expression.rows * expression.cols else set()
    if isinstance(expression, dict):
        return set().union(*(sp.sympify(value).free_symbols for value in expression.values())) if expression else set()
    return set(sp.sympify(expression).free_symbols)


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


def _wrap_matrix_result(expression, name=None):
    """Wrap a SymPy matrix, preserving the column-vector abstraction."""
    matrix = sp.Matrix(expression)
    if matrix.cols == 1:
        return SymbolicVector(matrix, name=name)
    return SymbolicMatrix(matrix, name=name)


def _vector_latex(vector):
    """Render a column vector as a row followed by a transpose marker."""
    entries = r",\; ".join(sp.latex(vector[i, 0]) for i in range(vector.rows))
    return rf"\left({entries}\right)^{{T}}"


def _vector_pretty(vector):
    entries = ", ".join(sp.pretty(vector[i, 0], use_unicode=True) for i in range(vector.rows))
    return f"({entries})ᵀ"


class SymbolicObject(ABC):
    """Base class for TNT symbolic wrappers around SymPy objects."""
    def __init__(self, expression, name=None, variables=None, parameters=None):
        self.expr = expression
        self.name = name
        available = _free_symbols(expression)
        self._variables = _normalize_symbol_group(variables, available, "variables")
        self._parameters = _normalize_symbol_group(parameters, available, "parameters")
        overlap = self._variables & self._parameters
        if overlap:
            raise ValueError(f"Symbols cannot be both variables and parameters: {overlap}.")

    @abstractmethod
    def _new(self, expression):
        """Construct a new object of the same symbolic type."""

    def _sympy_(self):
        return self.expr

    @property
    def variables(self):
        """Symbols explicitly classified as independent variables."""
        return tuple(sorted(self._variables, key=lambda symbol: symbol.name))

    @property
    def parameters(self):
        """Symbols explicitly classified as parameters."""
        return tuple(sorted(self._parameters, key=lambda symbol: symbol.name))

    def set_variables(self, variables, classify_remaining=True):
        """Set variables and, by default, classify every other free symbol as a parameter."""
        available = _free_symbols(self.expr)
        new_variables = _normalize_symbol_group(variables, available, "variables")
        self._variables = new_variables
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
        return self

    def unclassified_symbols(self):
        """Return free symbols not explicitly classified as variables or parameters."""
        return tuple(sorted(_free_symbols(self.expr) - self._variables - self._parameters,
                            key=lambda symbol: symbol.name))

    def _metadata_kwargs(self, expression):
        """Metadata to pass to a newly constructed wrapper of the same type."""
        available = _free_symbols(expression)
        return {
            "variables": self._variables & available,
            "parameters": self._parameters & available,
        }

    def copy(self):
        return self._new(self.expr)

    def sub(self, substitutions, simultaneous=True):
        substitutions = {unwrap(k): unwrap(v) for k, v in substitutions.items()}
        return self._new(self.expr.subs(substitutions, simultaneous=simultaneous))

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


class SymbolicExpression(SymbolicObject):
    """Wrapper for a scalar SymPy expression."""
    def __init__(self, expression, name=None, variables=None, parameters=None):
        expression = sp.sympify(unwrap(expression))
        if isinstance(expression, sp.MatrixBase):
            raise TypeError("SymbolicExpression represents a scalar; use SymbolicVector or SymbolicMatrix.")
        super().__init__(expression, name, variables=variables, parameters=parameters)

    def _new(self, expression):
        return SymbolicExpression(expression, name=self.name, **self._metadata_kwargs(expression))
    def __add__(self, other): return self._new(self.expr + unwrap(other))
    def __radd__(self, other): return self.__add__(other)
    def __sub__(self, other): return self._new(self.expr - unwrap(other))
    def __rsub__(self, other): return self._new(unwrap(other) - self.expr)
    def __mul__(self, other):
        result = self.expr * unwrap(other)
        return _wrap_matrix_result(result) if isinstance(result, sp.MatrixBase) else self._new(result)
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


class SymbolicVector(SymbolicObject):
    """Symbolic column vector; displayed as a row with a superscript transpose."""
    def __init__(self, expression, name=None, variables=None, parameters=None):
        vector = _as_column_vector(expression)
        if vector.rows == 0:
            raise ValueError("A SymbolicVector cannot be empty.")
        super().__init__(vector, name, variables=variables, parameters=parameters)

    def _new(self, expression):
        return SymbolicVector(expression, name=self.name, **self._metadata_kwargs(expression))

    def collect(self, variable=None, order="descending", symbols=None,
                expand_first=False, return_coeffs=False, **kwargs):
        """Collect every entry using the selected symbol order."""
        if return_coeffs:
            raise TypeError("return_coeffs=True is supported for SymbolicExpression, not vectors or matrices.")
        if variable is not None:
            if symbols is not None:
                raise ValueError("Pass either 'variable' or 'symbols', not both.")
            symbols = variable
        selected = _collection_symbols(self, symbols)
        collected = self.expr.applyfunc(
            lambda entry: _collect_expression(
                entry, selected, order=order,
                expand_first=expand_first, **kwargs
            )
        )
        return self._new(collected)

    @property
    def shape(self): return self.expr.shape
    @property
    def size(self): return self.expr.rows
    @property
    def T(self): return SymbolicMatrix(self.expr.T, name=self.name)
    @property
    def H(self): return SymbolicMatrix(self.expr.conjugate().T, name=self.name)
    def __len__(self): return self.size
    def __iter__(self):
        for entry in self.expr:
            yield SymbolicExpression(entry)
    def __getitem__(self, index):
        if isinstance(index, tuple):
            if len(index) != 2 or index[1] not in (0, -1):
                raise IndexError("A SymbolicVector has one column.")
            index = index[0]
        value = self.expr[index, 0]
        if isinstance(value, sp.MatrixBase): return _wrap_matrix_result(value)
        if isinstance(value, list): return SymbolicVector(value)
        return SymbolicExpression(value)
    def __add__(self, other):
        other = unwrap(other)
        if not isinstance(other, sp.MatrixBase): return NotImplemented
        if other.shape != self.shape: raise ValueError(f"Vector dimensions do not match: {self.shape} and {other.shape}.")
        return self._new(self.expr + other)
    def __radd__(self, other): return self.__add__(other)
    def __sub__(self, other):
        other = unwrap(other)
        if not isinstance(other, sp.MatrixBase): return NotImplemented
        if other.shape != self.shape: raise ValueError(f"Vector dimensions do not match: {self.shape} and {other.shape}.")
        return self._new(self.expr - other)
    def __rsub__(self, other):
        other = unwrap(other)
        if not isinstance(other, sp.MatrixBase): return NotImplemented
        if other.shape != self.shape: raise ValueError(f"Vector dimensions do not match: {self.shape} and {other.shape}.")
        return self._new(other - self.expr)
    def __mul__(self, other):
        other = unwrap(other)
        if isinstance(other, sp.MatrixBase):
            # A column vector on the right is another vector: use dot()/outer().
            if other.cols == 1:
                raise TypeError("Use dot() or outer() for vector-vector operations.")
            # A vector on the left denotes a row-vector/matrix product.
            if other.rows != self.size: raise ValueError(f"Incompatible dimensions for vector-matrix product: {self.shape} and {other.shape}.")
            return SymbolicVector((self.expr.T * other).T)
        return self._new(self.expr * other)
    def __rmul__(self, other):
        other = unwrap(other)
        if isinstance(other, sp.MatrixBase): return NotImplemented
        return self._new(other * self.expr)
    def __truediv__(self, scalar):
        scalar = unwrap(scalar)
        if isinstance(scalar, sp.MatrixBase): raise TypeError("A vector can only be divided by a scalar.")
        return self._new(self.expr / scalar)
    def __neg__(self): return self._new(-self.expr)
    def __matmul__(self, other):
        other = unwrap(other)
        if isinstance(other, SymbolicVector) or (isinstance(other, sp.MatrixBase) and other.cols == 1):
            return self.dot(other)
        if isinstance(other, sp.MatrixBase): return self * other
        return self.dot(other)
    def dot(self, other):
        other = _as_column_vector(other)
        if other.shape != self.shape: raise ValueError(f"Vector dimensions do not match: {self.shape} and {other.shape}.")
        return SymbolicExpression((self.expr.T * other)[0], name="Dot product")
    def inner(self, other):
        other = _as_column_vector(other)
        if other.shape != self.shape: raise ValueError(f"Vector dimensions do not match: {self.shape} and {other.shape}.")
        return SymbolicExpression((self.expr.conjugate().T * other)[0], name="Inner product")
    def outer(self, other):
        other = _as_column_vector(other)
        return SymbolicMatrix(self.expr * other.T, name="Outer product")
    def cross(self, other):
        other = _as_column_vector(other)
        if self.size != 3 or other.rows != 3: raise ValueError("The cross product is defined only for two 3-dimensional vectors.")
        return SymbolicVector(self.expr.cross(other), name="Cross product")
    def norm(self):
        """Return the Euclidean/Hermitian norm as a scalar expression."""
        return SymbolicExpression(sp.sqrt(self.inner(self).expr), name="Norm")
    def normalized(self):
        return self / self.norm().expr
    def normalize(self):
        """Return a normalized copy (does not modify this vector)."""
        return self.normalized()
    def _pretty(self): return _vector_pretty(self.expr)
    def tolatex(self): return _vector_latex(self.expr)
    def tonumpy(self, variables=None, modules="numpy"):
        function = super().tonumpy(variables, modules)
        def numerical_function(*args): return np.asarray(function(*args), dtype=complex).reshape(-1)
        return numerical_function


class SymbolicMatrix(SymbolicObject):
    """Wrapper for a general symbolic matrix."""
    def __init__(self, expression, name=None, variables=None, parameters=None):
        expression = unwrap(expression)
        super().__init__(sp.Matrix(expression), name, variables=variables, parameters=parameters)
    def _new(self, expression):
        return SymbolicMatrix(expression, name=self.name, **self._metadata_kwargs(expression))

    def collect(self, variable=None, order="descending", symbols=None,
                expand_first=False, return_coeffs=False, **kwargs):
        """Collect every entry using the selected symbol order."""
        if return_coeffs:
            raise TypeError("return_coeffs=True is supported for SymbolicExpression, not vectors or matrices.")
        if variable is not None:
            if symbols is not None:
                raise ValueError("Pass either 'variable' or 'symbols', not both.")
            symbols = variable
        selected = _collection_symbols(self, symbols)
        collected = self.expr.applyfunc(
            lambda entry: _collect_expression(
                entry, selected, order=order,
                expand_first=expand_first, **kwargs
            )
        )
        return self._new(collected)

    @property
    def shape(self): return self.expr.shape
    @property
    def T(self): return self._new(self.expr.T)
    @property
    def H(self): return self._new(self.expr.conjugate().T)
    @property
    def det(self):
        if self.expr.rows != self.expr.cols: raise ValueError("Determinant is defined only for square matrices.")
        return SymbolicExpression(self.expr.det(), name="Determinant")
    @property
    def inv(self):
        if self.expr.rows != self.expr.cols: raise ValueError("Inverse is defined only for square matrices.")
        return self._new(self.expr.inv())
    @property
    def trace(self):
        if self.expr.rows != self.expr.cols: raise ValueError("Trace is defined only for square matrices.")
        return SymbolicExpression(sp.trace(self.expr), name="Trace")
    def element(self, i, j): return SymbolicExpression(self.expr[i, j])
    def __getitem__(self, key):
        value = self.expr[key]
        if isinstance(value, sp.MatrixBase): return _wrap_matrix_result(value)
        if isinstance(value, list): return SymbolicVector(value)
        return SymbolicExpression(value)
    def __setitem__(self, key, value):
        self.expr[key] = unwrap(value)
    def __add__(self, other):
        other = unwrap(other)
        if isinstance(other, sp.MatrixBase):
            if other.shape != self.shape: raise ValueError(f"Matrix dimensions do not match: {self.shape} and {other.shape}.")
            return self._new(self.expr + other)
        return NotImplemented
    def __radd__(self, other): return self.__add__(other)
    def __sub__(self, other):
        other = unwrap(other)
        if isinstance(other, sp.MatrixBase):
            if other.shape != self.shape: raise ValueError(f"Matrix dimensions do not match: {self.shape} and {other.shape}.")
            return self._new(self.expr - other)
        return NotImplemented
    def __rsub__(self, other):
        other = unwrap(other)
        if isinstance(other, sp.MatrixBase):
            if other.shape != self.shape: raise ValueError(f"Matrix dimensions do not match: {self.shape} and {other.shape}.")
            return self._new(other - self.expr)
        return NotImplemented
    def __mul__(self, other):
        other = unwrap(other)
        if isinstance(other, sp.MatrixBase):
            if self.expr.cols != other.rows: raise ValueError(f"Incompatible matrix dimensions: {self.shape} and {other.shape}.")
            return _wrap_matrix_result(self.expr * other)
        return self._new(self.expr * other)
    def __rmul__(self, other):
        other = unwrap(other)
        if isinstance(other, sp.MatrixBase):
            if other.cols != self.expr.rows: raise ValueError(f"Incompatible matrix dimensions: {other.shape} and {self.shape}.")
            return _wrap_matrix_result(other * self.expr)
        return self._new(other * self.expr)
    def __matmul__(self, other): return self.__mul__(other)
    def __rmatmul__(self, other): return self.__rmul__(other)
    def __truediv__(self, scalar):
        scalar = unwrap(scalar)
        if isinstance(scalar, sp.MatrixBase): raise TypeError("A matrix can only be divided by a scalar.")
        return self._new(self.expr / scalar)
    def __neg__(self): return self._new(-self.expr)
    @property
    def rank(self): return self.expr.rank()
    def nullspace(self):
        """Return a list of SymbolicVector objects spanning the nullspace."""
        return [SymbolicVector(vector) for vector in self.expr.nullspace()]
    def eigenvals(self):
        raise NotImplementedError("Eigenvalue support is reserved for a future implementation.")
    def eigenvects(self):
        raise NotImplementedError("Eigenvector support is reserved for a future implementation.")
    def diagonalize(self):
        raise NotImplementedError("Matrix diagonalization is reserved for a future implementation.")
    def diagonal(self):
        return SymbolicSet({i: self.expr[i, i] for i in range(min(self.shape))}, name="Diagonal")
    def _pretty(self): return sp.pretty(self.expr, use_unicode=True)
    def tolatex(self): return sp.latex(self.expr)
    def tonumpy(self, variables=None, modules="numpy"):
        function = super().tonumpy(variables, modules)
        def numerical_function(*args): return np.asarray(function(*args), dtype=complex)
        return numerical_function


class SymbolicSet:
    """Collection of named or indexed scalar symbolic expressions."""
    def __init__(self, expressions, name=None, variables=None, parameters=None):
        self.expressions = {key: sp.sympify(unwrap(value)) for key, value in expressions.items()}
        if any(isinstance(v, sp.MatrixBase) for v in self.expressions.values()):
            raise TypeError("SymbolicSet stores scalar expressions, not vectors or matrices.")
        self.name = name
        available = _free_symbols(self.expressions)
        self._variables = _normalize_symbol_group(variables, available, "variables")
        self._parameters = _normalize_symbol_group(parameters, available, "parameters")
        overlap = self._variables & self._parameters
        if overlap:
            raise ValueError(f"Symbols cannot be both variables and parameters: {overlap}.")
    @property
    def expr(self): return self.expressions
    @property
    def symbols(self): return _free_symbols(self.expressions)
    @property
    def variables(self): return tuple(sorted(self._variables, key=lambda symbol: symbol.name))
    @property
    def parameters(self): return tuple(sorted(self._parameters, key=lambda symbol: symbol.name))
    def set_variables(self, variables, classify_remaining=True):
        """Set variables and, by default, classify all remaining symbols as parameters."""
        available = self.symbols
        new_variables = _normalize_symbol_group(variables, available, "variables")
        self._variables = new_variables
        if classify_remaining:
            self._parameters = available - new_variables
        else:
            self._parameters.difference_update(new_variables)
        return self
    def set_parameters(self, parameters):
        available = self.symbols
        new_parameters = _normalize_symbol_group(parameters, available, "parameters")
        self._parameters = new_parameters
        self._variables.difference_update(new_parameters)
        return self
    def set_symbol_groups(self, variables=None, parameters=None):
        new_variables = _normalize_symbol_group(variables, self.symbols, "variables")
        new_parameters = _normalize_symbol_group(parameters, self.symbols, "parameters")
        overlap = new_variables & new_parameters
        if overlap:
            raise ValueError(f"Symbols cannot be both variables and parameters: {overlap}.")
        self._variables, self._parameters = new_variables, new_parameters
        return self
    def unclassified_symbols(self):
        return tuple(sorted(self.symbols - self._variables - self._parameters,
                            key=lambda symbol: symbol.name))
    def __getitem__(self, key):
        expression = self.expressions[key]
        available = expression.free_symbols
        return SymbolicExpression(
            expression, name=str(key),
            variables=self._variables & available,
            parameters=self._parameters & available,
        )
    def __iter__(self): return iter(self.expressions)
    def __len__(self): return len(self.expressions)
    def keys(self): return self.expressions.keys()
    def values(self): return self.expressions.values()
    def items(self): return self.expressions.items()
    def _new(self, expressions):
        available = _free_symbols(expressions)
        return self.__class__(
            expressions, name=self.name,
            variables=self._variables & available,
            parameters=self._parameters & available,
        )
    def _binary(self, other, operation):
        other = unwrap(other)
        if isinstance(other, SymbolicSet):
            if self.expressions.keys() != other.expressions.keys(): raise ValueError("SymbolicSet operations require identical keys.")
            return self._new({k: operation(v, other.expressions[k]) for k, v in self.expressions.items()})
        return self._new({k: operation(v, other) for k, v in self.expressions.items()})
    def __add__(self, other): return self._binary(other, lambda a, b: a + b)
    def __radd__(self, other): return self.__add__(other)
    def __sub__(self, other): return self._binary(other, lambda a, b: a - b)
    def __rsub__(self, other): return self._binary(other, lambda a, b: b - a)
    def __mul__(self, other): return self._binary(other, lambda a, b: a * b)
    def __rmul__(self, other): return self.__mul__(other)
    def __truediv__(self, other): return self._binary(other, lambda a, b: a / b)
    def __neg__(self): return self._new({k: -v for k, v in self.expressions.items()})
    def sub(self, substitutions, simultaneous=True):
        substitutions = {unwrap(k): unwrap(v) for k, v in substitutions.items()}
        return self._new({k: v.subs(substitutions, simultaneous=simultaneous) for k, v in self.expressions.items()})
    def simplify(self, method="simplify"):
        methods = {"simplify": sp.simplify, "factor": sp.factor, "expand": sp.expand,
                   "cancel": sp.cancel, "together": sp.together}
        if method not in methods: raise ValueError(f"Unknown simplification method {method!r}. Choose from {tuple(methods)}.")
        return self._new({k: methods[method](v) for k, v in self.expressions.items()})

    def collect(self, variable=None, order="descending", symbols=None,
                expand_first=False, return_coeffs=False, **kwargs):
        """Collect each stored expression or return coefficients for each key."""
        if variable is not None:
            if symbols is not None:
                raise ValueError("Pass either 'variable' or 'symbols', not both.")
            symbols = variable
        if return_coeffs:
            if order is None:
                raise ValueError("return_coeffs=True requires order='ascending' or 'descending'.")
            selected = _collection_symbols(self, symbols)
            if symbols is None:
                generators = sorted(selected, key=lambda symbol: symbol.name)
            else:
                normalized = unwrap(symbols)
                generators = [normalized] if isinstance(normalized, sp.Symbol) else [unwrap(item) for item in normalized]
            return {
                key: [SymbolicExpression(value) for value in _polynomial_coefficients(expression, generators, order)]
                for key, expression in self.expressions.items()
            }
        selected = _collection_symbols(self, symbols)
        collected = {
            key: _collect_expression(
                expression, selected, order=order,
                expand_first=expand_first, **kwargs
            )
            for key, expression in self.expressions.items()
        }
        return self._new(collected)

    def group_by(self, variable, expand_first=True):
        """Backward-compatible alias for collecting by one variable."""
        return self.collect(variable=variable, expand_first=expand_first)

    def display(self, use_latex=False):
        if self.name: print(f"\n{self.name}\n{'=' * len(self.name)}")
        for key, value in self.expressions.items(): print(f"\n{key}:\n{sp.latex(value) if use_latex else sp.pretty(value, use_unicode=True)}")
        return self
    def tolatex(self): return {k: sp.latex(v) for k, v in self.expressions.items()}
    def tonumpy(self, variables=None, modules="numpy"):
        return {k: SymbolicExpression(v).tonumpy(variables, modules) for k, v in self.expressions.items()}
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
