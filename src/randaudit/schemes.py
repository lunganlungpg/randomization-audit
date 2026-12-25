"""Randomisation schemes to audit, and wrappers that repair algorithmic designs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .audit import Generator


def complete_blocks(v: int, b: int) -> Generator:
    """Fisher's randomised complete blocks."""
    return lambda rng: np.concatenate([rng.permutation(v) for _ in range(b)])


def completely_randomised(v: int, r: int) -> Generator:
    return lambda rng: rng.permutation(np.repeat(np.arange(v), r))


def relabelled(layouts: Sequence[np.ndarray]) -> Generator:
    """Choose one stored layout at random and rename its treatments at random.

    Renaming makes treatment estimates unbiased, because every treatment is equally
    likely on every plot. It does not change P_d, so it cannot repair the F test. Only a
    larger set of different layouts can.
    """
    layouts = [np.asarray(d) for d in layouts]
    v = int(max(d.max() for d in layouts)) + 1

    def draw(rng):
        return rng.permutation(v)[layouts[rng.integers(len(layouts))]]

    return draw


def with_symmetries(layouts: Sequence[np.ndarray], rows: int, cols: int) -> Generator:
    """As `relabelled`, and also mirror the field left-right and shuffle equal row blocks.

    For blocks that are single rows. Mirroring and reordering rows keep the distances
    between plots of one row, so designs stay about as efficient.
    """
    base = relabelled(layouts)

    def draw(rng):
        g = base(rng).reshape(rows, cols)[rng.permutation(rows)]
        return (g[:, ::-1] if rng.random() < 0.5 else g).ravel()

    return draw


def best_of(generator: Generator, criterion, tries: int) -> Generator:
    """Rerandomisation: draw several layouts and keep the best one."""
    return lambda rng: min((generator(rng) for _ in range(tries)), key=criterion)


def ar1_criterion(rows: int, cols: int, rho: float, nugget: float, v: int):
    """Average pairwise variance under row blocks and AR(1) x AR(1) errors."""
    n = rows * cols
    r, c = np.divmod(np.arange(n), cols)
    dist = np.abs(np.subtract.outer(r, r)) + np.abs(np.subtract.outer(c, c))
    Vi = np.linalg.inv((1 - nugget) * rho**dist + nugget * np.eye(n))
    W = (r[:, None] == np.arange(rows)).astype(float)
    M = Vi - Vi @ W @ np.linalg.solve(W.T @ Vi @ W, W.T @ Vi)

    def value(d):
        X = np.eye(v)[d]
        return float(2 * (np.trace(np.linalg.inv(X.T @ M @ X + 1 / v)) - 1) / (v - 1))

    return value


def swap_search(d: np.ndarray, blocks: np.ndarray, criterion) -> np.ndarray:
    """Improve a layout by swaps inside blocks until none helps."""
    d = d.copy()
    best = criterion(d)
    improved = True
    while improved:
        improved = False
        for b in np.unique(blocks):
            idx = np.flatnonzero(blocks == b)
            for s, i in enumerate(idx):
                for j in idx[s + 1 :]:
                    if d[i] == d[j]:
                        continue
                    d[i], d[j] = d[j], d[i]
                    value = criterion(d)
                    if value < best - 1e-12:
                        best, improved = value, True
                    else:
                        d[i], d[j] = d[j], d[i]
    return d


def elite_set(generator: Generator, blocks, criterion, size: int, rng, pool: int = 0) -> list:
    """The `size` best different layouts found from many random starts.

    Layouts that differ only in the names of the treatments count as one.
    """
    from .audit import canonical

    found: dict = {}
    limit = max(pool, 20 * size)
    for _ in range(limit):
        d = swap_search(np.asarray(generator(rng)), np.asarray(blocks), criterion)
        found.setdefault(canonical(d), d)
    if len(found) < size:
        raise ValueError(f"only {len(found)} different layouts found; increase pool")
    return sorted(found.values(), key=criterion)[:size]
