"""Audit randomisation schemes, above all those made by optimisers."""

from .audit import Report, audit, bias_ratio, canonical, expected_ratio, f_test, randomization_test
from .projections import f_statistic, null_projection, treatment_projection
from .schemes import (
    ar1_criterion,
    best_of,
    complete_blocks,
    completely_randomised,
    elite_set,
    relabelled,
    swap_search,
    with_symmetries,
)

__all__ = [
    "Report",
    "ar1_criterion",
    "audit",
    "best_of",
    "bias_ratio",
    "canonical",
    "complete_blocks",
    "completely_randomised",
    "elite_set",
    "expected_ratio",
    "f_statistic",
    "f_test",
    "null_projection",
    "randomization_test",
    "relabelled",
    "swap_search",
    "treatment_projection",
    "with_symmetries",
]
__version__ = "0.1.0"
