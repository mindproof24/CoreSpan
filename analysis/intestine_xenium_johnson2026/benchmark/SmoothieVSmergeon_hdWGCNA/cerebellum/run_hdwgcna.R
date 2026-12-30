root <- getwd()
.libPaths(c(file.path(root,'Rlib'),.libPaths())); library(Seurat);library(hdWGCNA);library(Matrix);library(jsonlite)
set.seed(0);WGCNA::enableWGCNAThreads(4);setwd(root)
t0<-proc.time()[3];timing<-list();tick<-function()proc.time()[3]
x<-readMM('data/counts.mtx'); genes<-readLines('data/genes.txt');spots<-read.csv('data/spots.csv',row.names=1,check.names=FALSE)
rownames(x)<-genes;colnames(x)<-rownames(spots)
s<-CreateSeuratObject(x,min.cells=0,min.features=0);stopifnot(identical(rownames(s),genes),identical(colnames(s),rownames(spots)))
s$sample<-'cerebellum'; xy<-as.matrix(spots[,c('x','y')]); storage.mode(xy)<-'double'; stopifnot(all(is.finite(xy))); colnames(xy)<-c('SPATIAL_1','SPATIAL_2')
s[['SPATIAL']]<-CreateDimReducObject(embeddings=xy,key='SPATIAL_',assay='RNA')
s<-SetupForWGCNA(s,wgcna_name='cerebellum',features=genes)
timing$input_setup_seconds<-tick()-t0;t<-tick()
# One global tissue group, no expression-cluster restrictions or ground-truth labels.
s<-MetacellsByGroups(s,group.by='sample',ident.group='sample',reduction='SPATIAL',dims=1:2,k=50,max_shared=15,assay='RNA',mode='average',target_metacells=1000,max_iter=5000)
s<-NormalizeMetacells(s,scale.factor=1000)
s<-SetDatExpr(s,group.by='sample',group_name='cerebellum',assay='RNA',layer='data')
timing$metacells_seconds<-tick()-t
write.csv(GetMetacellObject(s)@meta.data,'results/hd_metacells.csv')
t<-tick();s<-TestSoftPowers(s,corFnc='cor',networkType='signed');timing$soft_power_seconds<-tick()-t
pt<-GetPowerTable(s);write.csv(pt,'results/hd_soft_powers.csv',row.names=FALSE)
valid<-pt$Power[pt$SFT.R.sq>=.8 & pt$Power>3];fallback<-length(valid)==0
power<-if(fallback) pt$Power[which.max(ifelse(pt$Power>3,pt$SFT.R.sq,-Inf))] else min(valid)
t<-tick();s<-ConstructNetwork(s,soft_power=power,minModuleSize=10,corType='pearson',networkType='signed',TOMType='signed',tom_outdir='results/hd_TOM',tom_name='cerebellum',overwrite_tom=TRUE,randomSeed=0,nThreads=4)
timing$network_modules_seconds<-tick()-t
modules<-GetModules(s);write.csv(modules,'results/hdwgcna_modules.csv',row.names=FALSE)
timing$total_seconds<-tick()-t0;timing$soft_power<-power;timing$soft_power_fallback<-fallback;timing$metacells<-ncol(GetMetacellObject(s));timing$genes_used<-ncol(GetDatExpr(s));timing$input_spots<-ncol(s)
write_json(timing,'results/hdwgcna_timing.json',pretty=TRUE,auto_unbox=TRUE)
capture.output(sessionInfo(),file='results/R_session.txt');print(timing);print(table(modules$module))
