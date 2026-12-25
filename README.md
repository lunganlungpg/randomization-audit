![randomization-audit](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/randomization-audit/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/randomization-audit/actions/workflows/tests.yml)

Design software searches for one very good layout. A common repair is to rename the treatments at random and call the result randomised. This package takes *any* function that produces layouts and checks whether the F test keeps its meaning. It is written in Python, with the core also in R.

**[Try it in the browser](https://lunganlungpg.github.io/randomization-audit/)** · [Maths](docs/methods.md)

## What came out

Six treatments, four blocks of six plots in a row, smooth fields (correlation 0.8).

| Scheme | Variance of a comparison, random = 1 | Worst-case bias of the F test | Level of the 5 % F test | Power of the randomisation test |
| --- | ---: | ---: | ---: | ---: |
| Fisher: shuffle each block | 1.00 | none (1.09, sampling noise) | 5.0 % | 0.94 |
| best of 20 random layouts | 0.85 | 1.38 | 1.6 % | |
| 1 optimal layout, renamed | 0.76 | **infinite** | 1.0 % | **0** |
| 10 elite layouts, renamed | 0.77 | 8.3 | 0.9 % | 0.00 |
| 100 elite layouts, renamed | 0.77 | 4.3 | 0.7 % | 0.57 |
| 100 elite layouts, renamed, mirrored, rows shuffled | 0.79 | 1.5 | 0.9 % | 0.84 |

- **Renaming treatments does not repair validity.** It makes the estimates unbiased, but it leaves the treatment sum of squares exactly as it was. There is a field trend that always looks like a treatment effect.
- With one stored layout, the randomisation test *can never reject*: every renaming gives the same F value.
- Mirroring the field and shuffling equal blocks costs 2 to 3 % precision and removes most of the worst-case bias.
- In smooth fields the optimised layouts are about 23 % more precise, but ordinary ANOVA does not show it. It overestimates the error and rejects in 1 % instead of 5 % of null trials. Such designs need an analysis that models the spatial correlation.

![Elite set size, an optimised layout and the trend that fools it](assets/audit.svg)

## Quick start

```bash
git clone https://github.com/lunganlungpg/randomization-audit
cd randomization-audit
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/
Rscript r/tests/run.R       # the R version, checked against the same numbers
```

```python
import numpy as np
import randaudit as A

blocks = np.repeat(range(4), 6)


def my_generator(rng):  # put your own design software here
    return np.concatenate([rng.permutation(6) for _ in range(4)])


print(A.audit(my_generator, blocks, draws=500))
```

```r
source("r/R/audit.R")
layouts <- t(replicate(500, complete_blocks(6, 4)))   # one layout per row
audit_layouts(layouts, blocks = rep(1:4, each = 6))$worst_ratio
```

Repair an algorithmic design with `elite_set` and `with_symmetries`, then audit the result again.

## The idea in one formula

Let $Q$ remove block means and let $P_d$ be the projection behind the treatment sum of squares of layout $d$. For fixed plot effects $y$ and no treatment effects, treatment and error mean squares have the same expectation for **every** $y$ exactly when

$$\operatorname{E}(P_d) = \frac{r_T}{r_Q}\thinspace Q .$$

The largest eigenvalue of $\operatorname{E}(P_d)$ gives the worst case, and its eigenvector is the field trend that fools the scheme.

```mermaid
flowchart LR
  G[Any generator] --> D[Draw layouts]
  D --> P[Average projection E P]
  P --> V[Validity test]
  P --> W[Worst trend and bias]
  D --> U[Is every plot fair?]
  G --> T[Randomisation test]
```

## Limits

- Validity here is for the analysis with block effects. If you fit a spatial model, inference rests on that model and not on the randomisation.
- The audit is itself a sample. With few draws even a valid scheme shows a worst case above 1, so compare with the reference value that is reported next to it.
- The validity test shuffles plots inside blocks. For blocks of unequal size it also assumes that the information is spread evenly over the blocks.

## References

- Bailey, R. A. (1983). Restricted randomization. *Biometrika* 70, 183–198.
- Bailey, R. A. (1987). Restricted randomization: a practical example. *Journal of the American Statistical Association* 82, 712–719.
- Bailey, R. A. and Rowley, C. A. (1987). Valid randomization. *Proceedings of the Royal Society A* 410, 105–124. [doi:10.1098/rspa.1987.0030](https://doi.org/10.1098/rspa.1987.0030)
- Monod, H. and Bailey, R. A. (1993). Valid restricted randomization for unbalanced designs. *JRSS B* 55, 237–251.
- Morgan, K. L. and Rubin, D. B. (2012). Rerandomization to improve covariate balance in experiments. *Annals of Statistics* 40, 1263–1282. [arXiv:1207.5625](https://arxiv.org/abs/1207.5625)

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
