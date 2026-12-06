"""Check the integer graphs against the dated ChEMBL molecule and UniProt identifiers."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parent
checkpointProteins = {"Q15116", "Q9NZQ7", "P16410"}


def encode(pairs):
    medicines = sorted({drug for drug, protein in pairs})
    proteins = sorted({protein for drug, protein in pairs})
    drugIds = {drug: i for i, drug in enumerate(medicines)}
    proteinIds = {protein: i for i, protein in enumerate(proteins)}
    edges = sorted((drugIds[drug], proteinIds[protein]) for drug, protein in pairs)
    left, right = zip(*edges)
    # The identity of a graph fixes its random stream across all quarterly models.
    labels = (" ".join(medicines) + "|" + " ".join(proteins)).encode()
    packed = labels + np.array(left, dtype="<i4").tobytes() + np.array(right, dtype="<i4").tobytes()
    key = str(int.from_bytes(hashlib.sha256(packed).digest()[:8], "big"))
    return key, {"medicine": list(left), "protein": list(right)}


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save the rebuilt integer graphs to this file")
    args = parser.parse_args()
    source = defaultdict(set)
    with (folder / "TargetEdges.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            date = row["Public release date"]
            edge = row["ChEMBL molecule"], row["UniProt protein"]
            if edge in source[date]:
                raise ValueError("Repeated drug and protein in the same release")
            source[date].add(edge)
    rebuilt = {}
    for group in ("Full", "Strict", "Index"):
        dates = json.loads((folder / (group + "Neighbours.json")).read_text(encoding="utf-8"))
        for date, neighbourhood in dates.items():
            pairs = source[date]
            if group == "Strict":
                excluded = {drug for drug, protein in pairs if protein in checkpointProteins}
                pairs = {(drug, protein) for drug, protein in pairs if drug not in excluded}
            key, graph = encode(pairs)
            if key != neighbourhood["graph"]:
                raise ValueError(f"Graph identifier differs for {group}, {date}")
            if any(quarter < date for quarter in neighbourhood["quarters"]):
                raise ValueError("The graph was released after a review date")
            rebuilt[key] = graph
    reference = json.loads((folder / "Graphs.json").read_text(encoding="utf-8"))
    if rebuilt != reference:
        raise ValueError("The integer edge list differs from the named historical graph")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rebuilt, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{len(source)} public release dates and {len(rebuilt)} integer graphs verified.")


if __name__ == "__main__":
    run()
