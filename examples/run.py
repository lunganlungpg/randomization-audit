"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import sys

import figstyle as fs
import numpy as np

import randaudit as A

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])

V, B = 6, 4  # six treatments, four blocks; every block is one row of the field
BLOCKS = np.repeat(np.arange(B), V)
CRIT = A.ar1_criterion(B, V, 0.8, 0.1, V)
DRAWS, REF = (60, 19) if QUICK else (2000, 199)


def covariance(rho=0.8, nugget=0.1):
    r, c = np.divmod(np.arange(V * B), V)
    d = np.abs(np.subtract.outer(r, r)) + np.abs(np.subtract.outer(c, c))
    return (1 - nugget) * rho**d + nugget * np.eye(V * B)


def schemes(rng):
    fisher = A.complete_blocks(V, B)
    elite = A.elite_set(fisher, BLOCKS, CRIT, 10 if QUICK else 100, rng, 0 if QUICK else 3000)
    return elite, {
        "complete blocks": fisher,
        "best of 20 random": A.best_of(fisher, CRIT, 20),
        "1 optimal layout, renamed": A.relabelled(elite[:1]),
        "10 elite layouts, renamed": A.relabelled(elite[:10]),
        "100 elite layouts, renamed": A.relabelled(elite),
        "10 elite + symmetries": A.with_symmetries(elite[:10], B, V),
        "100 elite + symmetries": A.with_symmetries(elite, B, V),
    }


def main():
    rng = np.random.default_rng(1)
    elite, all_schemes = schemes(rng)
    random_value = np.mean(
        [CRIT(all_schemes["complete blocks"](rng)) for _ in range(20 if QUICK else 4000)]
    )
    S = covariance()
    root = np.linalg.cholesky(S)
    rows, reports = [], {}
    for name, g in all_schemes.items():
        r = A.audit(g, BLOCKS, DRAWS, REF, rng)
        reports[name] = r
        value = np.mean([CRIT(g(rng)) for _ in range(20 if QUICK else 4000)])
        fields = 100 if QUICK else 4000
        reject = np.mean(
            [A.f_test(g(rng), root @ rng.normal(size=V * B), BLOCKS) <= 0.05 for _ in range(fields)]
        )
        rows.append(
            dict(
                scheme=name,
                variance_vs_random=float(value / random_value),
                valid_p=r.p_value,
                worst_ratio=r.worst_ratio,
                reference_ratio=r.reference_ratio,
                ratio_smooth_field=A.expected_ratio(S, r, BLOCKS),
                f_test_level=float(reject),
                partitions=r.distinct_partitions,
            )
        )
    fs.table("schemes", rows, 3)

    # randomisation test: can it ever reject?
    tau = np.array([0, 0, 0, 0, 0, 2.0])
    power = []
    for name in ("complete blocks", "1 optimal layout, renamed", "10 elite layouts, renamed",
                 "100 elite layouts, renamed", "100 elite + symmetries"):  # fmt: skip
        g = all_schemes[name]
        p = []
        for _ in range(5 if QUICK else 300):
            d = g(rng)
            p.append(
                A.randomization_test(d, tau[d] + root @ rng.normal(size=V * B), g, BLOCKS, 199, rng)
            )
        power.append(
            dict(
                scheme=name, smallest_p=float(np.min(p)), power=float(np.mean(np.array(p) <= 0.05))
            )
        )
    fs.table("randomization_test", power, 3)

    fig, ax = fs.plt.subplots(1, 3, figsize=(11, 3.3), width_ratios=[1.15, 1, 1])
    sizes = [1, 2, 5, 10] if QUICK else [2, 3, 5, 10, 20, 50, 100]
    for wrap, color, label in (
        (lambda e: A.relabelled(e), fs.BLUE, "renamed only"),
        (lambda e: A.with_symmetries(e, B, V), fs.ORANGE, "renamed + symmetries"),
    ):
        ratio = [A.audit(wrap(elite[:k]), BLOCKS, DRAWS, 1, rng).worst_ratio for k in sizes]
        ax[0].plot(sizes, ratio, "o-", color=color, label=label, ms=5)
    ax[0].axhline(reports["complete blocks"].reference_ratio, color=fs.GREY, ls="--", lw=1.2)
    ax[0].text(2, reports["complete blocks"].reference_ratio * 1.04, "valid scheme", fontsize=9)
    ax[0].set(xscale="log", yscale="log", xlabel="layouts in the elite set",
              ylabel="worst-case E(MST) / E(MSE)", yticks=[1, 2, 5, 10, 20], xticks=[2, 5, 10, 20, 50, 100])  # fmt: skip
    ax[0].set_xticklabels(["2", "5", "10", "20", "50", "100"])
    ax[0].set_yticklabels(["1", "2", "5", "10", "20"])
    ax[0].minorticks_off()
    ax[0].legend()
    letters = np.array(list("ABCDEF"))
    fs.layout(ax[1], letters[elite[0]].reshape(B, V), "An optimised layout")
    w = reports["10 elite layouts, renamed"].worst_trend.reshape(B, V)
    span = np.abs(w).max()
    fs.layout(ax[2], [[f"{x / span:+.1f}" for x in r] for r in w],
              "Field trend that fools 10 elite layouts", np.clip(w / span, 0, 1) * 0.8)  # fmt: skip
    fs.save(fig, "audit")
    if not QUICK:
        (fs.ROOT / "results" / "elite_layouts.csv").write_text(
            "".join("".join(map(str, d)) + "\n" for d in elite)
        )


if __name__ == "__main__":
    main()
