"""gl_minimax_fit's Remez exchange (the same references, grid and exchange), which picks the polynomial degrees."""

import numpy as np


def minimax(f, lo, hi, count, even=False, relative=False):
    """Best uniform approximation with `count` Chebyshev coefficients (relative: weighted by 1 / |f|; even: in T_2k)."""
    cheb = np.polynomial.chebyshev
    m = (count - 1) // 2 if even else count - 1
    n = m + 2
    x_of = lambda u: 0.5 * (lo + hi) + 0.5 * (hi - lo) * (np.sqrt(np.clip(0.5 * (u + 1), 0, None)) if even else u)
    ref = -np.cos(np.pi * np.arange(n) / (m + 1))
    grid = -np.cos(np.pi * np.arange(64 * n) / (64 * n - 1))
    fg = f(x_of(grid))
    floor = 64 * np.finfo(float).eps * (1 if relative else np.abs(fg).max())
    best, best_worst = None, np.inf
    for _ in range(60):
        y = f(x_of(ref))
        a = np.concatenate([cheb.chebvander(ref, m), ((-1.0) ** np.arange(n) * (np.abs(y) if relative else 1))[:, None]], 1)
        sol = np.linalg.solve(a, y)
        err = (cheb.chebval(grid, sol[:-1]) - fg) / (np.abs(fg) if relative else 1)
        worst = np.abs(err).max()
        if worst >= best_worst:
            break
        best, best_worst = sol[:-1], worst
        if worst <= 1.001 * abs(sol[-1]) or worst <= floor:
            break
        starts = np.flatnonzero(np.r_[True, (err[1:] >= 0) != (err[:-1] >= 0)])
        ext = [b + int(np.argmax(np.abs(err[b:e]))) for b, e in zip(starts, np.r_[starts[1:], len(err)])]
        while len(ext) > n:
            ext.pop(0 if abs(err[ext[0]]) < abs(err[ext[-1]]) else -1)
        if len(ext) < n:
            break
        ref = grid[ext]
    coef = np.zeros(count)
    coef[:: 2 if even else 1][: m + 1] = best
    return lambda x: cheb.chebval((2 * x - (lo + hi)) / (hi - lo), coef)


def even_error(f, r):
    """The degree-d even fit's largest error on [-r, r], as a function of d."""
    x = np.linspace(0.0, r, 20001)
    return lambda d: float(np.abs(minimax(f, -r, r, d + 1, even=True)(x) - f(x)).max())


def smallest_degree(error, degrees, tolerance):
    """The smallest degree whose error is within the tolerance, else the largest."""
    d = next((d for d in degrees if error(d) <= tolerance), None)
    if d is None:
        print(f"  degree {degrees[-1]} errs by {error(degrees[-1]):.3g}, above {tolerance:g}")
    return d or degrees[-1]
