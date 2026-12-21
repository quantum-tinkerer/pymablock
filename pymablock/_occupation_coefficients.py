"""Scalar occupation coefficients of number-ordered forms."""

from collections.abc import Collection
from functools import lru_cache

import sympy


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
    if expression.is_Pow and expression.exp.is_negative:
        for factor in sympy.Mul.make_args(expression.base):
            if factor.free_symbols <= numbers and factor.is_nonzero is not True:
                return True
    return any(_contains_occupation_pole(arg, numbers) for arg in expression.args)
