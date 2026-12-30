args <- commandArgs(TRUE)
root <- normalizePath('..')
for(day in c('d54','d57')){
 d <- file.path(root,day,'data')
 genes <- readLines(file.path(d,'genes.txt'))
 cells <- read.csv(file.path(d,'spots.csv'),row.names=1)
 obs <- read.csv(file.path(root,'../../official_results',day,'cells.csv'),row.names=1)[rownames(cells),]
 X <- t(as.matrix(Matrix::readMM(file.path(d,'counts.mtx'))))
 stopifnot(all(rowSums(X)==obs$selected_total),all(obs$transcript_counts>0))
 fit <- CSCORE::CSCORE_IRLS_base(X,obs$transcript_counts)
 r <- fit$est
 p <- fit$p_value
 stopifnot(all(is.finite(r)),all(is.finite(p)))
 q <- matrix(0,ncol(X),ncol(X))
 q[upper.tri(q)] <- p.adjust(p[upper.tri(p)],'BH')
 r[q+t(q)>.05] <- 0
 adj <- WGCNA::adjacency.fromSimilarity(abs(r),power=1)
 dist <- 1-WGCNA::TOMsimilarity(adj)
 tree <- hclust(as.dist(dist),method='average')
 labels <- dynamicTreeCut::cutreeDynamic(tree,distM=dist,deepSplit=2,pamRespectsDendro=FALSE,minClusterSize=10)
 write.csv(data.frame(gene=genes,module=labels),paste0(day,'_modules.csv'),row.names=FALSE)
}
