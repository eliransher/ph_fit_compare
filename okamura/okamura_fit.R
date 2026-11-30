# Okamura's EM for PH distributions, via the authors' R package mapfit
# (https://github.com/okamumu/mapfit, CRAN "mapfit").
#
#   general PH, CF1 : refined EM of Okamura, Dohi & Trivedi (2011)
#   hyper-Erlang    : EM with shape (branch structure) selection
#
# Usage
#   Rscript okamura_fit.R key=value ...
#
#   model=ph|cf1|herlang     PH class
#   n=<int>                  number of phases
#   mode=point|group|density_ph
#     point      : data=<csv> one column of samples, or two columns x,weight
#                  (weighted points, e.g. a quadrature of a known density)
#     group      : data=<csv> two columns break,count (last count may be NA,
#                  last break may be Inf)
#     density_ph : target_alpha=<csv>, target_Q=<csv>; fits the PH density
#                  with phfit.density (double-exponential quadrature)
#   out=<prefix>             writes <prefix>_alpha.csv, <prefix>_Q.csv,
#                            <prefix>_info.csv
#   maxiter=2000 reltol=1.49e-8 abstol=Inf seed=1
#   shape_method=increment|all   (herlang) shape search
#   lbound=1 ubound=NA           (herlang) min / max number of Erlang branches
#
# All fits record user CPU time (from mapfit) and wall time.

suppressPackageStartupMessages(library(mapfit))

args <- commandArgs(trailingOnly = TRUE)
kv <- list()
for (a in args) {
  p <- regexpr("=", a, fixed = TRUE)
  if (p < 1) stop("argument without '=': ", a)
  kv[[substr(a, 1, p - 1)]] <- substr(a, p + 1, nchar(a))
}
get <- function(k, default = NULL) if (is.null(kv[[k]])) default else kv[[k]]
num <- function(k, default) {
  v <- get(k, default)
  if (is.character(v) && tolower(v) %in% c("inf", "+inf")) Inf else as.numeric(v)
}

model_name <- get("model")
n <- as.integer(get("n"))
mode <- get("mode", "point")
out <- get("out")
if (is.null(model_name) || is.na(n) || is.null(out)) stop("model, n and out are required")

set.seed(as.integer(get("seed", "1")))

opts <- list(maxiter = as.integer(get("maxiter", "2000")),
             reltol = num("reltol", sqrt(.Machine$double.eps)),
             abstol = num("abstol", Inf),
             shape.method = get("shape_method", "increment"),
             lbound = as.integer(get("lbound", "1")),
             ubound = if (get("ubound", "NA") == "NA") NA else as.integer(get("ubound")),
             shape.verbose = FALSE,
             cf1.verbose = FALSE)

skel <- switch(model_name,
               ph = ph(n),
               cf1 = cf1(n),
               herlang = herlang(n),
               stop("unknown model: ", model_name))

wall0 <- proc.time()
res <- switch(mode,
  point = {
    d <- read.csv(get("data"), header = FALSE)
    if (ncol(d) >= 2) {
      do.call(phfit.point, c(list(ph = skel, x = d[[1]], weights = d[[2]]), opts))
    } else {
      do.call(phfit.point, c(list(ph = skel, x = d[[1]]), opts))
    }
  },
  group = {
    d <- read.csv(get("data"), header = FALSE, na.strings = c("NA", ""))
    breaks <- d[[1]]
    counts <- d[[2]][-length(breaks)]
    do.call(phfit.group, c(list(ph = skel, counts = counts, breaks = breaks), opts))
  },
  density_ph = {
    ta <- as.numeric(as.matrix(read.csv(get("target_alpha"), header = FALSE)))
    tQ <- as.matrix(read.csv(get("target_Q"), header = FALSE))
    tgt <- ph(alpha = ta, Q = tQ, xi = -rowSums(tQ))
    # deformula probes x up to ~1e10+, where dphase's uniformization needs a
    # Poisson vector of length ~ rate * x and fails ("cannot create
    # std::vector larger than max_size()").  Cut the density at x_cut with
    # P(X > x_cut) < tail_eps; the neglected mass is below tail_eps.
    tail_eps <- num("tail_eps", 1e-15)
    x_cut <- ph.mean(tgt)
    while (as.numeric(pphase(x_cut, ph = tgt, lower.tail = FALSE)) > tail_eps) x_cut <- 1.5 * x_cut
    f <- function(x, ...) {
      v <- numeric(length(x))
      ok <- x <= x_cut
      if (any(ok)) v[ok] <- as.numeric(dphase(x[ok], ph = tgt))
      v
    }
    do.call(phfit.density, c(list(ph = skel, f = f), opts))
  },
  stop("unknown mode: ", mode))
wall <- (proc.time() - wall0)[["elapsed"]]

m <- res$model
shape <- ""
if (model_name == "herlang") {
  shape <- paste(m$shape(), collapse = " ")
  m <- as.gph(m)
}
alpha <- as.numeric(m$alpha())
Q <- as.matrix(m$Q())

write.table(matrix(alpha, nrow = 1), paste0(out, "_alpha.csv"), sep = ",",
            row.names = FALSE, col.names = FALSE)
write.table(Q, paste0(out, "_Q.csv"), sep = ",", row.names = FALSE, col.names = FALSE)

info <- data.frame(
  key = c("model", "n", "mode", "llf", "kl", "iter", "maxiter", "converged",
          "aerror", "rerror", "cpu_user_s", "wall_s", "shape", "phases_out"),
  value = c(model_name, n, mode, res$llf,
            if (is.null(res$KL)) NA else res$KL,
            res$iter, opts$maxiter,
            if (is.null(res$convergence)) NA else res$convergence,
            res$aerror, res$rerror, res$ctime, wall, shape, length(alpha)))
write.csv(info, paste0(out, "_info.csv"), row.names = FALSE)
