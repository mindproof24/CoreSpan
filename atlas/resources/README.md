# Human interaction overlays

## Reactome

[reactome_human.csv.gz](reactome_human.csv.gz) contains 18,097 distinct undirected human gene pairs derived from [Reactome](https://reactome.org/download-data), © Reactome contributors, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The repository's MIT software licence does not apply to these data.

We filtered Reactome PSI-MITAB records to human endpoints, mapped UniProt identifiers to gene symbols, restricted them to the 19,261-gene reference panel used in preprocessing and collapsed 57,223 records by unordered gene pair. Source and target are in lexical order. Sign is unknown. This is a filtered snapshot. The original release number was not recorded in the exported table.

Cite Milacic M et al. [The Reactome Pathway Knowledgebase 2024](https://doi.org/10.1093/nar/gkad1025).

## CollecTRI

[collectri_human.csv.gz](collectri_human.csv.gz) is a filtered adaptation of the human signed regulons from [Müller-Dott et al., CollecTRI](https://doi.org/10.1093/nar/gkad841) and the [CollecTRI contributors](https://github.com/saezlab/CollecTRI). We removed self-pairs, restricted endpoints to the same reference panel and retained 20,080 of 28,359 study pairs (17,438 positive and 2,642 negative). Signs were converted from ±1 to text. The resources and references columns preserve row-level attribution.

The TF adaptation is shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Upstream notices remain applicable. See [OmniPath resource metadata](https://omnipathdb.org/info) and the original resources below. Retain attribution and licence notices, indicate changes and share adaptations under the same terms.

- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — ExTRI, TFactS, SIGNOR, Pavlidis2021, CytReg, GOA and IntAct contributors.
- [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) — [TRRUST](https://www.grnpedia.org/trrust/) contributors.
- [Academic Free License 3.0](https://opensource.org/license/AFL-3.0) — [GEREDB](https://pubmed.ncbi.nlm.nih.gov/31617460/) contributors.

To rebuild from the study table run `python atlas/resources/build_collectri.py edges.csv collectri_human.csv.gz`. Every listed source must be in the allowlist. Rows attributed even partly to NTNU.Curated, HTRI or DoRothEA-A were omitted.

## Joint intestinal atlas

Across the original four cores, the bundle reproduces six Reactome matches and one negative TF annotation (ID2 → CDH1). The four kinase matches attributed to [OmniPath](https://doi.org/10.15252/msb.20209923) require a separate local table.
