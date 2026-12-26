"""Audit of a randomisation scheme given as a function that draws layouts.

A scheme is valid for the usual F test if, for every fixed pattern of plot effects and
no treatment effects, the expected treatment mean square equals the expected error mean
square. With P_d the treatment projection of layout d this holds exactly when

    E(P_d) = (r_T / r_Q) Q,

so the average projection is all we need to look at.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import stats

from .projections import f_statistic, null_projection, treatment_projection

Generator = Callable[[np.random.Generator], np.ndarray]


@dataclass(frozen=True)
class Report:
    """Result of `audit`."""

    draws: int
    distinct_layouts: int
    distinct_partitions: int
    treatment_df: int
    error_df: int
    worst_ratio: float
    reference_ratio: float
    worst_trend: np.ndarray
    distance: float
    reference_distance: float
    p_value: float
    plot_p_value: float
    pair_entropy: float
    same_treatment: np.ndarray
    mean_projection: np.ndarray

    def __str__(self) -> str:
        verdict = "no evidence against validity" if self.p_value > 0.05 else "NOT valid"
        return "\n".join(
            [
                f"layouts drawn             {self.draws} ({self.distinct_layouts} different, "
                f"{self.distinct_partitions} up to renaming treatments)",
                f"each treatment everywhere p = {self.plot_p_value:.3f}",
                f"validity of the F test    {verdict} (p = {self.p_value:.3f})",
                f"worst-case bias           E(MST)/E(MSE) = {self.worst_ratio:.2f} "
                f"(a valid scheme shows {self.reference_ratio:.2f} with this many draws)",
                f"pair entropy              {self.pair_entropy:.3f} (1 = all pairs equally likely)",
            ]
        )


def bias_ratio(trend, mean_projection: np.ndarray, Q: np.ndarray, rt: int) -> float:
    """E(MST) / E(MSE) for a fixed trend without treatment effects."""
    y = np.asarray(trend, float)
    re = round(np.trace(Q)) - rt
    t = y @ mean_projection @ y
    e = y @ Q @ y - t
    return float("inf") if e <= 1e-12 * (y @ Q @ y) else float((t / rt) / (e / re))


def _ratio(share: float, rt: int, rq: int) -> float:
    """Ratio of mean squares when treatments get this share of a trend."""
    return float("inf") if share > 1 - 1e-12 else (share / rt) / ((1 - share) / (rq - rt))


def expected_ratio(V: np.ndarray, report: Report, blocks) -> float:
    """E(MST) / E(MSE) without treatment effects when the plot errors have covariance V.

    Below 1 the F test is too cautious and the error mean square hides the precision of
    the design. Above 1 it rejects too often.
    """
    Q = null_projection(blocks)
    t = np.sum(report.mean_projection * V)
    e = np.sum(Q * V) - t
    return float((t / report.treatment_df) / (e / report.error_df))


def canonical(d: np.ndarray) -> tuple:
    """Same tuple for layouts that differ only in the names of the treatments."""
    names: dict = {}
    return tuple(names.setdefault(k, len(names)) for k in np.asarray(d).tolist())


def _shuffle(blocks: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random plot permutation that keeps the block structure."""
    members = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    order = np.arange(len(members))
    if len({len(m) for m in members}) == 1:
        order = rng.permutation(len(members))
    out = np.empty(len(blocks), int)
    for target, source in zip(members, order):
        out[target] = rng.permutation(members[source])
    return out


def audit(
    generator: Generator,
    blocks,
    draws: int = 500,
    reference: int = 199,
    rng: np.random.Generator | None = None,
) -> Report:
    """Draw layouts and test whether the scheme is valid.

    The p-value is Monte Carlo: the same layouts, each with its plots shuffled inside the
    blocks (which is a valid scheme), show how far the average projection strays by chance.
    """
    rng = np.random.default_rng() if rng is None else rng
    blocks = np.asarray(blocks)
    n = len(blocks)
    Q = null_projection(blocks)
    layouts = [np.asarray(generator(rng)) for _ in range(draws)]
    treatments = np.unique(np.concatenate(layouts))
    P = np.stack([treatment_projection(d, Q) for d in layouts])
    rank = np.rint(np.trace(P, axis1=1, axis2=2)).astype(int)
    if len(set(rank)) > 1:
        raise ValueError("layouts have different treatment degrees of freedom")
    rt, rq = int(rank[0]), round(np.trace(Q))
    target = rt / rq * Q
    mean = P.mean(0)
    distance = float(np.sum((mean - target) ** 2))
    ref, ref_top = [], []
    for _ in range(reference):
        total = np.zeros((n, n))
        for p in P:
            s = _shuffle(blocks, rng)
            total += p[np.ix_(s, s)]
        ref.append(np.sum((total / draws - target) ** 2))
        ref_top.append(np.linalg.eigvalsh(total / draws)[-1])
    p_value = (1 + np.sum(np.array(ref) >= distance)) / (reference + 1)

    values, vectors = np.linalg.eigh(mean)
    worst = vectors[:, -1]
    counts = np.stack([(np.array(layouts) == k).sum(0) for k in treatments], 1)
    expected = counts.sum(0) / n
    # one chi-square test per plot with Bonferroni's correction: plots are not independent
    per_plot = np.sum((counts - expected) ** 2 / expected, 1)
    plot_p = min(1.0, n * stats.chi2.sf(per_plot.max(), len(treatments) - 1))
    same = np.mean([d[:, None] == d[None] for d in layouts], 0)
    pairs = same[np.triu_indices(n, 1)]
    open_pairs = pairs if len(np.unique(blocks)) == 1 else same[
        (blocks[:, None] < blocks[None])
    ]  # fmt: skip
    q = open_pairs[open_pairs > 0] / open_pairs.sum()
    entropy = float(-np.sum(q * np.log(q)) / np.log(len(open_pairs)))
    return Report(
        draws,
        len({tuple(d.tolist()) for d in layouts}),
        len({canonical(d) for d in layouts}),
        rt,
        rq - rt,
        bias_ratio(worst, mean, Q, rt),
        _ratio(float(np.mean(ref_top)), rt, rq) if ref else float("nan"),
        worst,
        distance,
        float(np.mean(ref)) if ref else float("nan"),
        float(p_value),
        float(plot_p),
        entropy,
        same,
        mean,
    )


def _measured(d, y, blocks) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which plots have a yield, their yields, and the block projection for them."""
    y = np.asarray(y, float)
    keep = np.isfinite(y)
    Q = null_projection(np.asarray(blocks)[keep])
    if round(np.trace(Q)) <= round(np.trace(treatment_projection(np.asarray(d)[keep], Q))):
        raise ValueError("no degrees of freedom are left for the error")
    return keep, y[keep], Q


def f_test(d, y, blocks) -> float:
    """p-value of the ordinary F test. Plots without a yield (NaN) are left out."""
    keep, y, Q = _measured(d, y, blocks)
    d = np.asarray(d)[keep]
    rt = round(np.trace(treatment_projection(d, Q)))
    return float(stats.f.sf(f_statistic(d, y, Q), rt, round(np.trace(Q)) - rt))


def randomization_test(
    d, y, generator: Generator, blocks, draws: int = 499, rng: np.random.Generator | None = None
) -> float:
    """p-value from redrawing the layout with the same generator that made it.

    The level is exact whatever the generator is, as long as it is the one really used. A
    generator with few essentially different layouts can never give a small p-value.

    Plots without a yield (NaN) are left out of every redrawn layout. The level stays exact if
    the same plots would have been lost under any other layout (hail, a broken fence), but not
    if a treatment itself caused the loss.
    """
    rng = np.random.default_rng() if rng is None else rng
    keep, y, Q = _measured(d, y, blocks)
    f = f_statistic(np.asarray(d)[keep], y, Q)
    other = [f_statistic(np.asarray(generator(rng))[keep], y, Q) for _ in range(draws)]
    return float((1 + np.sum(np.array(other) >= f * (1 - 1e-7))) / (draws + 1))
