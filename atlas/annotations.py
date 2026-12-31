"""Optional symbol-based priors, applied only after core selection."""
from pathlib import Path

import pandas as pd

REACTOME = Path(__file__).with_name("resources") / "reactome_human.csv.gz"


COLLECTRI = REACTOME.with_name("collectri_human.csv.gz")
BUNDLES = {"reactome": (REACTOME,), "collectri": (COLLECTRI,),
           "human": (COLLECTRI, REACTOME)}


def attach_annotations(adata, interactions):
    """Replace annotations in place using exact, case-sensitive gene symbols."""
    paths = BUNDLES.get(interactions, (interactions,))
    table = pd.concat([pd.read_csv(path, dtype=str, keep_default_na=False)
                       for path in paths], ignore_index=True)
    if not {"source", "target", "layer"} <= set(table):
        raise ValueError("Expected source, target and layer columns in interaction CSV")
    if not table.layer.isin(["reactome", "tf", "kinase"]).all():
        raise ValueError("Expected reactome, tf or kinase in layer")
    signs = table.get("sign", table.get("regulatory_sign", pd.Series("", index=table.index)))
    table["sign"] = signs.str.strip().str.lower().replace({
        "1": "positive", "1.0": "positive", "-1": "negative", "-1.0": "negative",
        "": "unknown", "0": "unknown", "0.0": "unknown"})
    if not table.sign.isin(["positive", "negative", "unknown"]).all():
        raise ValueError("Expected positive, negative or unknown sign (+/-1 or 0 also accepted)")
    total = 0
    for core in adata.uns["cores"].values():
        index = {gene: i for i, gene in enumerate(core["genes"])}
        subset = table.loc[table.source.isin(index) & table.target.isin(index),
                           ["source", "target", "layer", "sign"]].copy()
        for key in ("source", "target"):
            subset[key] = subset[key].map(index).astype("int64")
        core["annotations"] = subset.drop_duplicates().reset_index(drop=True)
        total += len(core["annotations"])
    return total
