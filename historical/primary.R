# Recalculate the reference chemical posterior from 25 dated neighbours.
# Run from the release directory.
dir <- file.path("results", "historical")
args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 0) dir <- args[1]
dir.create(dir, recursive = TRUE, showWarnings = FALSE)
records <- read.csv(file.path("historical", "Chemical evidence.csv"),
                    stringsAsFactors = FALSE, check.names = FALSE)
data <- data.frame(x = records[["Exposed events"]], n = records[["Exposed total"]],
                   controlX = records[["Control events"]], controlN = records[["Control total"]],
                   peerX = records[["Neighbour events"]], peerN = records[["Neighbour totals"]])
probs <- numeric(nrow(data))
convergence <- integer(nrow(data))
for (i in 1:nrow(data)) {
    if (data$controlX[i] == 0) { probs[i] <- 0; next }
    counts <- as.numeric(strsplit(data$peerX[i], " ", fixed=TRUE)[[1]])
    sizes <- as.numeric(strsplit(data$peerN[i], " ", fixed=TRUE)[[1]])
    stopifnot(length(counts)==25, length(sizes)==25, all(counts<=sizes))
    objective <- function(z) {
        a <- exp(z[1]); b <- exp(z[2])
        -sum(lgamma(counts+a)-lgamma(a)+lgamma(sizes-counts+b)-lgamma(b)+lgamma(a+b)-lgamma(sizes+a+b))
    }
    fit <- nlminb(c(0,0), objective,lower=log(c(.001,.001)),upper=log(c(100,100)))
    probs[i] <- pbeta(data$controlX[i]/data$controlN[i],exp(fit$par[1])+data$x[i],exp(fit$par[2])+data$n[i]-data$x[i])
    convergence[i] <- fit$convergence
}
stopifnot(nrow(records) == 13807, all(is.finite(probs)), all(probs >= 0 & probs <= 1))
result <- records[c("Review quarter", "Ingredient", "Event code", "Report counting")]
result[["Recalculated reference posterior"]] <- probs
result[["Archived reference posterior"]] <- records[["Reference posterior"]]
result[["Absolute difference"]] <- abs(probs - records[["Reference posterior"]])
result[["Solver convergence code"]] <- convergence
write.csv(result, file.path(dir, "Reference chemical refits.csv"), row.names = FALSE)
print(c(posteriors = nrow(result), maximum = max(result[["Absolute difference"]]),
        disagreement = sum((probs < 0.05) != (records[["Reference posterior"]] < 0.05)),
        convergence = sum(convergence != 0)))
