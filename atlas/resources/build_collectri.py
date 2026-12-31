"""Extract the distributable TF subset from the study's combined edges.csv."""
import csv
import gzip
import io
import sys

SOURCES = {"ExTRI", "GEREDB", "TRRUST", "TFactS", "SIGNOR", "Pavlidis2021",
           "CytReg", "GOA", "IntAct"}


def build(source, destination):
    rows = []
    with open(source, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["layer"] != "tf" or row["database"] != "CollecTRI":
                continue
            if not set(row["resources"].split(";")) <= SOURCES:
                continue
            sign = {1: "positive", -1: "negative"}[float(row["regulatory_sign"])]
            rows.append((row["source"], row["target"], "tf", sign,
                         row["resources"], row["references"]))
    if not rows or len({r[:2] for r in rows}) != len(rows):
        raise ValueError("Expected distinct CollecTRI pairs")
    with gzip.GzipFile(filename=destination, mode="wb", mtime=0) as raw:
        with io.TextIOWrapper(raw, encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["source", "target", "layer", "sign", "resources", "references"])
            writer.writerows(rows)


if __name__ == "__main__":
    build(*sys.argv[1:])
