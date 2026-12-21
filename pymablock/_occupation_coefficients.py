"""Scalar occupation coefficients of number-ordered forms."""

from collections.abc import Collection, Iterator
from functools import lru_cache

import sympy
from sympy.functions.elementary.piecewise import Piecewise


# The scans below run on every coefficient built during perturbation theory.
# `Basic.has` walks the whole tree on each call, while coefficients of successive
# orders share most of their subtrees. Caching the recursion per node visits each
# shared subtree once; this removes most of the scanning overhead in spin and
# fermion models. The bounded caches hold only scalar SymPy expressions.
@lru_cache(maxsize=4096)
def _is_singular(expression: sympy.Basic) -> bool:
    """Return whether an evaluated expression contains an infinity or NaN."""
    return expression in (sympy.zoo, sympy.nan, sympy.oo, -sympy.oo) or any(
        _is_singular(arg) for arg in expression.args
    )


@lru_cache(maxsize=4096)
def _has_piecewise(expression: sympy.Basic) -> bool:
    """Return whether an expression contains a Piecewise node."""
    return isinstance(expression, Piecewise) or any(
        _has_piecewise(arg) for arg in expression.args
    )


def _occupation_pole_possible(
    expression: sympy.Expr, number_symbols: Collection[sympy.Symbol]
) -> bool:
    """Return whether a denominator of occupations alone may vanish.

    Scalar parameters are generic, so denominators containing them are trusted.
    """
    numbers = frozenset(number_symbols)
    return _contains_occupation_pole(expression, numbers)


@lru_cache(maxsize=4096)
def _contains_occupation_pole(expression, numbers):
    if isinstance(expression, Piecewise):
        return False
    if expression.is_Pow and expression.exp.is_negative:
        for factor in sympy.Mul.make_args(expression.base):
            if factor.free_symbols <= numbers and factor.is_nonzero is not True:
                return True
    return any(_contains_occupation_pole(arg, numbers) for arg in expression.args)


@lru_cache(maxsize=1024)
def _equal_value_indicator(left: sympy.Expr, right: sympy.Expr | int) -> sympy.Expr:
    """Return the scalar indicator of ``left == right`` (1 if equal, else 0).

    Inputs are scalar occupation expressions or values, not quantum operators.
    A symbolic condition is represented by a two-branch SymPy Piecewise.
    """
    return sympy.Piecewise((1, sympy.Eq(left, right)), (0, True))


def _is_indicator(expression: Piecewise) -> bool:
    """Return whether a Piecewise has the two-branch 0/1 indicator shape."""
    return (
        len(expression.args) == 2
        and expression.args[0].expr == 1
        and expression.args[1] == (0, sympy.true)
    )


def _iter_fixed_number_indicators(
    expression: sympy.Expr, number_symbols: Collection[sympy.Symbol]
) -> Iterator[tuple[sympy.Piecewise, sympy.Symbol, sympy.Expr]]:
    """Find 0/1 Piecewise indicators that fix one number symbol to a value.

    Yield ``(indicator, number_symbol, selected_value)`` for equalities linear
    in one supplied symbol with a nonzero numeric slope; the selected value may
    depend affinely on other occupations. Other conditional
    expressions are ignored; no general equation solving is attempted.
    """
    for delta in expression.atoms(sympy.Piecewise) if number_symbols else ():
        if not _is_indicator(delta) or not isinstance(delta.args[0].cond, sympy.Equality):
            continue
        equation = sympy.expand(delta.args[0].cond.lhs - delta.args[0].cond.rhs)
        for n in sorted(
            set(number_symbols) & delta.free_symbols, key=sympy.default_sort_key
        ):
            slope = equation.coeff(n)
            if slope.is_number and slope and not (equation - slope * n).has(n):
                yield delta, n, sympy.cancel(n - equation / slope)
                break


@lru_cache(maxsize=1024)
def _simplify_on_fixed_numbers(
    coefficient: sympy.Expr,
    number_symbols: tuple[sympy.Symbol, ...],
    nonnegative: tuple[sympy.Symbol, ...],
) -> sympy.Expr:
    """Simplify a scalar coefficient where fixed-number indicators equal 1.

    Discard indicators selecting noninteger values or negative values for symbols
    listed in ``nonnegative``. For each remaining numeric selection ``n == v``,
    evaluate the coefficient at ``n = v`` while preserving its value elsewhere.
    Factor structurally equal correction weights when the background is free of
    that occupation, preserving per-mode selections without expanding coefficients.
    Leave it unsplit if a selected value is a pole, so undefined values cannot
    corrupt other sectors. The bounded cache stores scalar expressions only.
    """
    replacements, points = {}, {}
    for delta, n, value in _iter_fixed_number_indicators(coefficient, number_symbols):
        if not value.is_number:
            continue
        if value.is_integer is False or (n in nonnegative and value < 0):
            replacements[delta] = sympy.S.Zero
        else:
            replacements[delta] = _equal_value_indicator(n, value)
            points.setdefault(n, set()).add(value)
    coefficient = coefficient.xreplace(replacements)
    for n, values in sorted(
        points.items(), key=lambda item: sympy.default_sort_key(item[0])
    ):
        indicators = {_equal_value_indicator(n, v) for v in values}
        inactive = dict.fromkeys(indicators, sympy.S.Zero)
        background = coefficient.xreplace(inactive)
        # Keep a pole inside its original coefficient rather than spreading
        # undefined point values to the other occupation sectors.
        weights = {}
        for v in sorted(values, key=sympy.default_sort_key):
            selected = coefficient.xreplace({n: v})
            base = background.xreplace({n: v})
            if any(
                _is_singular(value) or _occupation_pole_possible(value, number_symbols)
                for value in (selected, base)
            ):
                break
            weights[_equal_value_indicator(n, v)] = selected - base
        if len(weights) != len(values):
            continue
        common = next(iter(weights.values()))
        # Extract weights even for affine sums so undistributed zeros cancel.
        # Equal weights can stay factored over all spectator modes. A background
        # depending on n can contain new indicators that need the old sum to cancel.
        coefficient = background + (
            common * sum(indicators)
            if not background.has(n)
            and all(weight == common for weight in weights.values())
            else sum(delta * weight for delta, weight in weights.items())
        )
    return coefficient
