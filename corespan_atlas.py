"""Build an offline UMAP network atlas from a prepared atlas or a raw-count panel."""
import argparse
from pathlib import Path

import anndata as ad
from corespan import build_atlas, gene_mask, prepare_counts, validate_counts
from corespan.preprocessing import _counts

from atlas.annotations import BUNDLES, attach_annotations
from atlas.export_atlas import export_atlas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output", nargs="?", help="Destination HTML file")
    parser.add_argument("--check", action="store_true", help="Check expression inputs without fitting")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--log1p-cp10k", metavar="X_OR_LAYER", help="Use existing natural log1p(CP10K) expression directly")
    mode.add_argument("--counts", metavar="X_OR_LAYER", help="Discover cores using X or a named raw-count layer")
    parser.add_argument("--cluster-key", default="leiden")
    parser.add_argument("--min-genes", type=int, default=10, help="Minimum genes per core (default 10)")
    parser.add_argument("--max-genes", type=int, default=30, help="Maximum genes per core (default 30)")
    parser.add_argument("--min-detection", type=float, default=.05, help="Minimum fraction of cells detecting a gene (default 0.05)")
    parser.add_argument("--keep-ribo", action="store_true", help="Keep RPL, RPS, MRPL and MRPS prefixes")
    parser.add_argument("--keep-mt", action="store_true", help="Keep MT- symbols")
    parser.add_argument("--exclude-genes", default="", help="Additional comma-separated symbols to remove")
    parser.add_argument("--title", default="Network atlas")
    parser.add_argument("--interactions", help="human (both layers), collectri, reactome, or a CSV[.gz] path")
    args = parser.parse_args()
    if args.interactions and args.interactions not in BUNDLES and args.output and Path(args.interactions).resolve() == Path(args.output).resolve():
        parser.error("Choose an output path different from the interaction table.")
    filters = dict(min_detection=args.min_detection, keep_ribo=args.keep_ribo,
                   keep_mt=args.keep_mt, exclude_genes=args.exclude_genes)
    matrix = args.counts or args.log1p_cp10k
    if args.check and not matrix:
        parser.error("Specify --counts or --log1p-cp10k with X or a layer name for --check.")
    if not args.check and not args.output:
        parser.error("Provide an output path, e.g. atlas.html.")
    if args.output and Path(args.input).resolve() == Path(args.output).resolve():
        parser.error("Choose an output path different from the input.")
    obj = ad.read_h5ad(args.input)
    try:
        if args.check:
            validate_counts(obj, _counts(obj, matrix), args.cluster_key, args.min_genes, args.max_genes, log1p_cp10k=bool(args.log1p_cp10k))
            n = gene_mask(obj, _counts(obj, matrix), **filters).sum()
            if n < args.min_genes:
                raise ValueError("Too few genes after detection and symbol filters.")
            print(f"{n:,} genes pass detection and symbol filters before variance screening.")
            print(f"Input OK: {obj.n_obs:,} cells, {obj.n_vars:,} genes, "
                  f"{obj.obs[args.cluster_key].nunique()} clusters, 2D UMAP.")
            return
        if matrix:
            result = build_atlas(obj, args.output, counts=matrix, log1p_cp10k=bool(args.log1p_cp10k), cluster_key=args.cluster_key,
                                 min_genes=args.min_genes, max_genes=args.max_genes, title=args.title, interactions=args.interactions, **filters)
            print(f"Graph input: {result.n_vars:,} of {obj.n_vars:,} genes.")
        elif "cores" in obj.uns:
            result = obj
            if args.interactions:
                attach_annotations(obj, args.interactions)
            export_atlas(obj, args.output, args.title)
        else:
            parser.error("For discovery, specify --counts or --log1p-cp10k with X or a layer name and --cluster-key COLUMN.")
    except ValueError as exc:
        parser.error(str(exc))
    if args.interactions:
        matches = sum(len(c["annotations"]) for c in result.uns["cores"].values())
        print(f"Matched {matches} within-core annotations.")
    print(f"Saved {len(result.uns['cores'])} components. Open {Path(args.output).resolve().as_uri()}")


if __name__ == "__main__":
    main()
