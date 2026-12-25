# Run from the repository root: Rscript r/tests/run.R
source("r/R/audit.R")
near <- function(a, b, tol = 1e-8) stopifnot(max(abs(a - b)) < tol)

# the same numbers as the Python package
x <- as.matrix(read.csv("tests/fixture_layouts.csv", header = FALSE))
expected <- read.csv("tests/fixture_expected.csv")
blocks <- rep(1:4, each = 6)
got <- audit_layouts(x, blocks, reference = 9)
near(got$worst_ratio, expected$worst_ratio)
near(got$distance, expected$distance)

# projections
Q <- null_projection(blocks)
P <- treatment_projection(x[1, ], Q)
near(P %*% P, P)
near(P %*% Q, P)
near(sum(diag(P)), 5)

# renaming treatments does not change the projection
near(treatment_projection(sample.int(6)[x[1, ]], Q), P)

set.seed(1)
valid <- audit_layouts(t(replicate(200, complete_blocks(6, 4))), blocks)
fixed <- audit_layouts(t(replicate(200, relabelled(x[1, , drop = FALSE]))), blocks)
stopifnot(valid$p_value > 0.05, fixed$p_value <= 0.01, is.infinite(fixed$worst_ratio))
cat("R checks passed\n")
