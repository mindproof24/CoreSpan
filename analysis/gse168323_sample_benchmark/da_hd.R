source_dir <- normalizePath('.')
root <- normalizePath(file.path(source_dir, 'da_author'))
setwd(root)
library(hdWGCNA)
library(Seurat)
library(Matrix)
# Preserve matrix dimensions for WGCNA's single-candidate reassignment case.
# This changes only the in-memory function in this R process.
fn <- WGCNA::blockwiseConsensusModules
source_text <- paste(deparse(body(fn),width.cutoff=500L),collapse='\n')
pattern <- 'scoreAll[modGenes[candidates], ]'
stopifnot(length(gregexpr(pattern,source_text,fixed=TRUE)[[1]])==1L,grepl(pattern,source_text,fixed=TRUE))
body(fn) <- parse(text=sub(pattern,'scoreAll[modGenes[candidates], , drop=FALSE]',source_text,fixed=TRUE))[[1]]
assignInNamespace('blockwiseConsensusModules',fn,'WGCNA')
fit <- function(d) {
  prev <- setwd(tempdir()); on.exit(setwd(prev))
  set.seed(42)
  genes <- readLines(file.path(dirname(d),'genes.txt'))
  meta <- read.csv(file.path(d,'cells.csv'),row.names=1)
  counts <- as(readMM(file.path(d,'counts.mtx')),'CsparseMatrix')
  # Retain the original library size in metacell log normalization.
  counts <- rbind(counts,Matrix(meta$depth-colSums(counts),nrow=1,sparse=TRUE))
  rownames(counts) <- c(genes,'OffPanelUMI');colnames(counts) <- rownames(meta)
  s <- CreateSeuratObject(counts,meta.data=meta)
  pcs <- as.matrix(read.table(file.path(d,'pcs.txt')))
  rownames(pcs) <- colnames(s);colnames(pcs) <- paste0('PC_',seq_len(ncol(pcs)))
  s[['pca']] <- CreateDimReducObject(embeddings=pcs,key='PC_',assay='RNA')
  s <- SetupForWGCNA(s,wgcna_name='benchmark',features=genes)
  s <- MetacellsByGroups(s,group.by='sample',ident.group='sample',reduction='pca',dims=1:20,k=25,max_shared=10,min_cells=50,mode='average',target_metacells=200,max_iter=5000)
  s <- NormalizeMetacells(s,scale.factor=1e4)
  s <- SetDatExpr(s,group.by='sample',group_name=unique(meta$sample),assay='RNA',layer='data')
  stopifnot(setequal(colnames(GetDatExpr(s)),genes))
  s <- ConstructNetwork(s,soft_power=6,minModuleSize=10,corType='pearson',networkType='signed',TOMType='signed',tom_outdir=file.path(tempdir(),'TOM'),tom_name='fit',overwrite_tom=TRUE,randomSeed=42,nThreads=2)
  write.csv(GetModules(s),file.path(d,'hd_modules.csv'),row.names=FALSE)
  writeLines('completed in isolated R scratch directory',file.path(d,'hd_complete.txt'))
}
bounds <- as.integer(commandArgs(trailingOnly=TRUE))
jobs <- readLines('jobs.txt')
stopifnot(length(jobs)>0)
indices <- if(length(bounds)==2) seq(bounds[1],bounds[2]) else seq_along(jobs)
stopifnot(all(indices %in% seq_along(jobs)))
for (i in indices) {
  d <- jobs[i]
  if(!file.exists(file.path(d,'hd_complete.txt'))) fit(d)
  print(paste('Finished',i,d));gc()
}
