"""Projections behind the analysis of variance of a blocked experiment."""

from __future__ import annotations

import numpy as np


def null_projection(blocks) -> np.ndarray:
    """Q: projection that removes block means. Treatments and error both live in its range."""
    blocks = np.asarray(blocks)
    same = (blocks[:, None] == blocks[None]).astype(float)
    return np.eye(len(blocks)) - same / same.sum(1)


def treatment_projection(d, Q: np.ndarray) -> np.ndarray:
    """P_d = Q X (X' Q X)^+ X' Q: projection on the treatment space after removing blocks.

    y' P_d y is the sum of squares for treatments adjusted for blocks.
    """
    d = np.asarray(d)
    X = (d[:, None] == np.unique(d)[None]).astype(float)
    QX = Q @ X
    return QX @ np.linalg.pinv(X.T @ QX, rcond=1e-9, hermitian=True) @ QX.T


def f_statistic(d, y, Q: np.ndarray) -> float:
    """F statistic for equal treatment effects, adjusted for blocks."""
    P = treatment_projection(d, Q)
    rt = round(np.trace(P))
    re = round(np.trace(Q)) - rt
    y = np.asarray(y, float)
    sst = y @ P @ y
    return float((sst / rt) / ((y @ Q @ y - sst) / re))
