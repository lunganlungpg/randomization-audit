# Projection that removes block means.
null_projection <- function(blocks) {
  same <- outer(blocks, blocks, "==") + 0
  diag(length(blocks)) - same / rowSums(same)
}

# Moore-Penrose inverse of a symmetric matrix.
pinv_sym <- function(A, tol = 1e-9) {
  e <- eigen((A + t(A)) / 2, symmetric = TRUE)
  keep <- abs(e$values) > tol * max(abs(e$values))
  V <- e$vectors[, keep, drop = FALSE]
  V %*% (t(V) / e$values[keep])
}

# Projection on the treatment space after removing blocks.
treatment_projection <- function(d, Q) {
  X <- outer(d, sort(unique(d)), "==") + 0
  QX <- Q %*% X
  QX %*% pinv_sym(crossprod(X, QX)) %*% t(QX)
}

# E(MST) / E(MSE) for a fixed trend and no treatment effects.
bias_ratio <- function(trend, mean_projection, Q, rt) {
  re <- round(sum(diag(Q))) - rt
  total <- sum(trend * (Q %*% trend))
  tr <- sum(trend * (mean_projection %*% trend))
  if (total - tr <= 1e-12 * total) return(Inf)
  (tr / rt) / ((total - tr) / re)
}

shuffle_within <- function(blocks) {
  members <- split(seq_along(blocks), blocks)
  from <- if (length(unique(lengths(members))) == 1) sample(length(members)) else seq_along(members)
  out <- integer(length(blocks))
  for (k in seq_along(members)) {
    m <- members[[from[k]]]
    out[members[[k]]] <- m[sample.int(length(m))]
  }
  out
}

# Audit a matrix of layouts, one layout per row.
audit_layouts <- function(layouts, blocks, reference = 99) {
  Q <- null_projection(blocks)
  P <- lapply(seq_len(nrow(layouts)), function(i) treatment_projection(layouts[i, ], Q))
  rank <- vapply(P, function(p) round(sum(diag(p))), 0)
  if (length(unique(rank)) > 1) stop("layouts have different treatment degrees of freedom")
  rt <- rank[1]
  rq <- round(sum(diag(Q)))
  target <- rt / rq * Q
  mean_p <- Reduce(`+`, P) / length(P)
  distance <- sum((mean_p - target)^2)
  ref <- replicate(reference, {
    total <- matrix(0, length(blocks), length(blocks))
    for (p in P) {
      s <- shuffle_within(blocks)
      total <- total + p[s, s]
    }
    sum((total / length(P) - target)^2)
  })
  worst <- eigen(mean_p, symmetric = TRUE)$vectors[, 1]
  list(
    worst_ratio = bias_ratio(worst, mean_p, Q, rt), worst_trend = worst,
    distance = distance, p_value = (1 + sum(ref >= distance)) / (reference + 1),
    mean_projection = mean_p, treatment_df = rt, error_df = rq - rt
  )
}

# Randomised complete blocks: one layout.
complete_blocks <- function(v, b) as.vector(replicate(b, sample.int(v)))

# Draw one of the stored layouts (rows of a matrix) and rename its treatments at random.
relabelled <- function(layouts) sample.int(max(layouts))[layouts[sample.int(nrow(layouts), 1), ]]
