# Methods

## Setting

There are $n$ plots in blocks. Under the null hypothesis the response is a fixed vector $y$ (soil, slope, history). Only the layout $d$ is random. Let $Z$ be the block incidence matrix, $X_d$ the treatment incidence matrix and

$$Q = I - Z(Z^\top Z)^{-1}Z^\top, \qquad P_d = QX_d\thinspace (X_d^\top Q X_d)^{+}\thinspace X_d^\top Q .$$

$y^\top P_d\thinspace  y$ is the treatment sum of squares adjusted for blocks, with $r_T = \operatorname{rank} P_d$ degrees of freedom. $y^\top (Q - P_d)\thinspace y$ is the error sum of squares with $r_E = r_Q - r_T$.

## Validity

A scheme is valid if $\operatorname{E}(\mathrm{MS}_T) = \operatorname{E}(\mathrm{MS}_E)$ for every fixed $y$. Assume all layouts have the same $r_T$ and put $\bar P = \operatorname{E}(P_d)$. The condition reads

$$\frac{y^\top \bar P y}{r_T} = \frac{y^\top (Q - \bar P) y}{r_E} \quad\text{for all } y .$$

Both sides are quadratic forms of symmetric matrices, so the matrices must be equal: $\bar P / r_T = (Q - \bar P)/r_E$. Solving gives

$$\boxed{\ \bar P = \frac{r_T}{r_Q}\thinspace Q\ }$$

For complete blocks with equal replication, $P_d = X_dX_d^\top/b - \mathbf 1\mathbf 1^\top/n$. The condition then says that the probability of the same treatment is the same for all pairs of plots in different blocks, which is the usual combinatorial condition.

**Renaming.** If $\pi$ is a permutation of the treatments, then $X_{\pi d} = X_d\Pi$ and $P_{\pi d} = P_d$. Renaming therefore never changes $\bar P$. For a single layout $\bar P = P_d$ has eigenvalues 1 and 0 only.

## Worst case

For a unit vector $y$ in the range of $Q$ with $\lambda = y^\top \bar P y$,

$$\frac{\operatorname{E}(\mathrm{MS}_T)}{\operatorname{E}(\mathrm{MS}_E)} = \frac{\lambda / r_T}{(1-\lambda)/r_E},$$

which increases with $\lambda$. The worst trend is the eigenvector of the largest eigenvalue. For random fields with covariance $V$ replace $y^\top \bar P y$ by $\operatorname{tr}(\bar P V)$; this is `expected_ratio`.

## Testing validity from a sample

`audit` draws $M$ layouts and computes $D = \lVert \bar P_M - \tfrac{r_T}{r_Q}Q\rVert_F^2$. Even for a valid scheme $D > 0$ by chance. For the reference, every drawn layout gets its own random shuffle of plots within blocks (and of equal blocks). Shuffled layouts come from a valid scheme with the same sizes and replications, so their $D$ values show the chance level. The p-value is $(1 + \#\lbrace D^\ast \ge D\rbrace )/(R+1)$.

Three simpler checks are reported too:

- **Every plot fair:** a chi-square test per plot for equal treatment probabilities, with Bonferroni's correction.
- **Pair entropy:** $-\sum q_{ij}\log q_{ij}/\log m$, where $q_{ij}$ is proportional to the probability that plots $i, j$ of different blocks get the same treatment and $m$ is the number of such pairs. It is 1 when all pairs are equally likely.
- **Number of different layouts** up to renaming. If it is $K$, the randomisation test with the F statistic has at most $K$ different values.

## Randomisation test

`randomization_test` compares the observed F with F values for layouts redrawn from the same generator and the same $y$. If the generator is the one that was really used, the observed layout is one more draw, so the p-value is exact at any level. Exactness says nothing about power: the smallest reachable p-value is about $1/K$.

## Examples

The spatial criterion is the average variance of a pairwise difference under row blocks and AR(1)×AR(1) errors with correlation 0.8 and 10 % unstructured variance. Elite layouts are the best different results of 3000 swap searches. Levels come from 4000 simulated fields per scheme (standard error about 0.3 percentage points). The power is for one treatment that is 2 standard deviations better, from 300 trials with 199 redraws each.

## Checks

- Validity of complete blocks by full enumeration of 36 layouts.
- $P_d$ is idempotent, and $y^\top P_d y$ equals the difference of two regression residual sums for an incomplete-block design.
- The audit's p-value is calibrated for a valid scheme.
- Python and R give the same numbers for the layouts in `tests/fixture_layouts.csv`.
