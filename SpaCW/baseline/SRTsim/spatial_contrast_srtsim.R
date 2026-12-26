# Fixed-coordinate adapter for the package's new-location rank generator.
args <- commandArgs(trailingOnly=TRUE)
suppressPackageStartupMessages(library(SRTsim))
rank_counts <- getFromNamespace("srtsim_simulate_count_rank_diff", "SRTsim")
if (args[[1]] == "version") {
    cat(as.character(packageVersion("SRTsim")), "\n")
    quit(status=0)
}
root <- args[[1]]
p <- as.integer(args[[2]])
n <- as.integer(args[[3]])
m <- as.integer(args[[4]])
k <- as.integer(args[[5]])
read_matrix <- function(file, nr, nc, type, size, byrow) {
    con <- file(file.path(root, file), "rb")
    on.exit(close(con))
    values <- readBin(con, type, n=nr*nc, size=size, endian="little")
    stopifnot(length(values)==nr*nc)
    matrix(values, nr, nc, byrow=byrow)
}
gene_names <- paste0("g",seq_len(p))
train_names <- paste0("r",seq_len(n))
counts <- read_matrix("train.bin",p,n,integer(),4,FALSE)
dimnames(counts) <- list(gene_names,train_names)
xy <- read_matrix("xy.bin",n,2,double(),8,TRUE)
locations <- data.frame(x=xy[,1],y=xy[,2],label=rep("domain",n),row.names=train_names)
neighbors <- read_matrix("neighbors.bin",m,k,integer(),4,TRUE)
stopifnot(all(neighbors>=1),all(neighbors<=n))
fit_path <- file.path(root,"fit.rds")
if (file.exists(fit_path)) {
    fitted <- readRDS(fit_path)
} else {
    set.seed(42)
    fitted <- srtsim_fit(createSRT(count_in=counts,loc_in=locations),sim_scheme="tissue")
    stopifnot(identical(colnames(refCounts(fitted)),train_names))
    stopifnot(all(refCounts(fitted)==counts))
    saveRDS(fitted,paste0(fit_path,".tmp"))
    stopifnot(file.rename(paste0(fit_path,".tmp"),fit_path))
}
for (seed in as.integer(args[-seq_len(5)])) {
    path <- file.path(root,paste0(seed,".bin"))
    if (file.exists(path)) next
    set.seed(seed)
    rownames(neighbors) <- paste0("target",seq_len(m))
    params <- EstParam(fitted)[[1]]
    active <- params$gene_sel1
    if (length(active)>=2L) {
        x <- rank_counts(model_params=params, realdata=counts, rr=1, nn_num=k,
                         nn_mat=neighbors, nn_func="ransam", numCores=1, breaktie="random")
    } else {
        # The package's matrix-based implementation assumes at least two
        # fitted genes. Apply its single-gene sampling and rank rule directly.
        x <- matrix(0,p,m,dimnames=list(gene_names,rownames(neighbors)))
        if (length(active)==1L) {
            donor <- apply(neighbors,1,function(v) v[sample.int(length(v),1L)])
            par <- unlist(params$marginal_param1[1,],use.names=FALSE)
            sim <- rbinom(m,1,1-par[1])*rnbinom(m,size=par[2],mu=par[3])
            if (!any(sim>0)) sim[sample.int(m,1L)] <- 1
            x[active,] <- sort(sim)[rank(counts[active,donor],ties.method="random")]
        }
    }
    stopifnot(ncol(x)==m, all(gene_names %in% rownames(x)))
    x <- x[gene_names,,drop=FALSE]
    stopifnot(all(is.finite(x)), all(x>=0), all(x==round(x)),max(x)<=.Machine$integer.max)
    con <- file(paste0(path,".tmp"),"wb")
    writeBin(as.integer(x),con,size=4,endian="little")
    close(con)
    stopifnot(file.rename(paste0(path,".tmp"),path))
}
