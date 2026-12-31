# Human Reactome pairs

[reactome_human.csv.gz](reactome_human.csv.gz) contains 18,097 distinct undirected human gene pairs derived from [Reactome](https://reactome.org/download-data), © Reactome contributors, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The repository's MIT software licence does not apply to these data.

We filtered Reactome PSI-MITAB records to human endpoints, mapped UniProt identifiers to gene symbols, restricted them to the 19,261-gene reference panel used in preprocessing and collapsed 57,223 records by unordered gene pair. Source and target are in lexical order. Sign is unknown. This is a filtered snapshot. The original release number was not recorded in the exported table.

Cite Milacic M et al. [The Reactome Pathway Knowledgebase 2024](https://doi.org/10.1093/nar/gkad1025).

The joint intestinal atlas also used [CollecTRI](https://doi.org/10.1093/nar/gkad841) and a kinase compilation whose four within-core matches were attributed to [OmniPath](https://doi.org/10.15252/msb.20209923). Those layers are not distributed here. The bundled subset reproduces six Reactome matches across the four original joint cores. Reproducing all eleven annotations requires the original combined table. Consult the terms of each upstream resource before sharing annotated exports.
