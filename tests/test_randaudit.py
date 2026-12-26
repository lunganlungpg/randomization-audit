from pathlib import Path

import numpy as np
import pytest

import randaudit as A

V, B = 6, 4
BLOCKS = np.repeat(np.arange(B), V)
HERE = Path(__file__).parent


@pytest.fixture
def rng():
    return np.random.default_rng(1)


def test_projection_properties(rng):
    Q = A.null_projection(BLOCKS)
    P = A.treatment_projection(A.complete_blocks(V, B)(rng), Q)
    assert np.allclose(P @ P, P)
    assert np.allclose(P @ Q, P)
    assert np.trace(P) == pytest.approx(V - 1)


def test_sum_of_squares_matches_regression_for_incomplete_blocks(rng):
    blocks = np.repeat(np.arange(6), 3)
    d = np.array([0, 1, 2, 0, 3, 4, 1, 3, 5, 2, 4, 5, 0, 1, 5, 2, 3, 4])
    y = rng.normal(size=18)
    Z, X = np.eye(6)[blocks], np.eye(6)[d]

    def rss(M):
        return np.sum((y - M @ np.linalg.lstsq(M, y, rcond=None)[0]) ** 2)

    P = A.treatment_projection(d, A.null_projection(blocks))
    assert y @ P @ y == pytest.approx(rss(Z) - rss(np.hstack([Z, X])))


def test_renaming_treatments_never_changes_the_projection(rng):
    Q = A.null_projection(BLOCKS)
    d = A.complete_blocks(V, B)(rng)
    assert np.allclose(
        A.treatment_projection(rng.permutation(V)[d], Q), A.treatment_projection(d, Q)
    )


def test_complete_blocks_are_valid_by_enumeration():
    """All 6 x 6 layouts of 3 treatments in 2 blocks: E(P) = r_T / r_Q Q exactly."""
    from itertools import permutations

    blocks = np.repeat([0, 1], 3)
    Q = A.null_projection(blocks)
    layouts = [np.r_[a, b] for a in permutations(range(3)) for b in permutations(range(3))]
    mean = np.mean([A.treatment_projection(d, Q) for d in layouts], 0)
    assert np.allclose(mean, 2 / 4 * Q)


def test_audit_separates_valid_from_invalid(rng):
    valid = A.audit(A.complete_blocks(V, B), BLOCKS, 300, 99, rng)
    fixed = A.audit(A.relabelled([A.complete_blocks(V, B)(rng)]), BLOCKS, 300, 99, rng)
    assert valid.p_value > 0.05
    assert valid.worst_ratio == pytest.approx(valid.reference_ratio, rel=0.15)
    assert fixed.p_value == pytest.approx(0.01)
    assert fixed.worst_ratio == float("inf")
    assert fixed.distinct_partitions == 1
    assert fixed.plot_p_value > 0.01  # renaming does make every plot fair
    assert "NOT valid" in str(fixed)


def test_audit_p_value_is_calibrated():
    p = [
        A.audit(
            A.complete_blocks(3, 3), np.repeat([0, 1, 2], 3), 40, 19, np.random.default_rng(s)
        ).p_value
        for s in range(60)
    ]
    assert np.mean(np.array(p) <= 0.1) < 0.25
    assert 0.35 < np.mean(p) < 0.68


def test_expected_ratio_is_one_for_independent_errors(rng):
    r = A.audit(A.relabelled([A.complete_blocks(V, B)(rng)]), BLOCKS, 20, 9, rng)
    assert A.expected_ratio(np.eye(V * B), r, BLOCKS) == pytest.approx(1)


def test_randomization_test_with_one_layout_has_no_power(rng):
    g = A.relabelled([A.complete_blocks(V, B)(rng)])
    d = g(rng)
    y = 100.0 * d + rng.normal(size=V * B)
    assert A.f_test(d, y, BLOCKS) < 1e-6
    assert A.randomization_test(d, y, g, BLOCKS, 99, rng) == 1.0


def test_randomization_test_keeps_its_level(rng):
    g = A.complete_blocks(4, 3)
    blocks = np.repeat([0, 1, 2], 4)
    y = np.arange(12.0) ** 2  # any fixed field
    p = [A.randomization_test(g(rng), y, g, blocks, 39, rng) for _ in range(300)]
    assert abs(np.mean(np.array(p) <= 0.05) - 0.05) < 0.045


def test_search_and_elite_set(rng):
    crit = A.ar1_criterion(B, V, 0.8, 0.1, V)
    elite = A.elite_set(A.complete_blocks(V, B), BLOCKS, crit, 5, rng)
    assert len({A.canonical(d) for d in elite}) == 5
    assert crit(elite[0]) < np.mean([crit(A.complete_blocks(V, B)(rng)) for _ in range(50)])
    d = A.with_symmetries(elite, B, V)(rng)
    assert all(sorted(d[BLOCKS == b]) == list(range(V)) for b in range(B))


def test_fixture_shared_with_r():
    x = np.loadtxt(HERE / "fixture_layouts.csv", delimiter=",", dtype=int)
    it = iter(x)
    r = A.audit(lambda _: next(it), BLOCKS, len(x), 9, np.random.default_rng(0))
    expected = np.genfromtxt(HERE / "fixture_expected.csv", delimiter=",", names=True)
    assert r.worst_ratio == pytest.approx(float(expected["worst_ratio"]))
    assert r.distance == pytest.approx(float(expected["distance"]))


def test_lost_plots_do_not_look_significant():
    """One missing yield used to give the smallest possible p-value."""
    rng = np.random.default_rng(4)
    blocks = np.repeat(range(5), 4)
    draw = A.complete_blocks(4, 5)
    p = []
    for _ in range(120):
        d, y = draw(rng), rng.normal(size=20) + blocks
        y[rng.choice(20, 2, replace=False)] = np.nan
        p.append(A.randomization_test(d, y, draw, blocks, draws=99, rng=rng))
    assert np.mean(np.array(p) <= 0.05) < 0.12  # the level holds
    assert 0.4 < np.mean(p) < 0.6


def test_leaving_out_a_plot_equals_deleting_it():
    rng = np.random.default_rng(5)
    blocks = np.repeat(range(5), 4)
    d, y = A.complete_blocks(4, 5)(rng), rng.normal(size=20)
    gap = y.copy()
    gap[7] = np.nan
    keep = np.arange(20) != 7
    assert A.f_test(d, gap, blocks) == pytest.approx(A.f_test(d[keep], y[keep], blocks[keep]))
    with pytest.raises(ValueError, match="degrees of freedom"):
        A.f_test([0, 1, 0, 1], [1.0, 2, np.nan, np.nan], [0, 0, 1, 1])
