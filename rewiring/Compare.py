"""Compare refitted observed and randomized networks with the archived probabilities."""
import argparse
import csv
from pathlib import Path

import numpy as np

referenceFolder = Path(__file__).resolve().parent.parent / "network" / "data"
groups = {"Full": ("Primary", 147, 200), "Extended": ("Long chain", 147, 40),
          "Strict": ("Index and graph exclusion", 136, 200), "Index": ("Index exclusion", 136, 200)}
probabilityTolerance = 0.000005
tieTolerance = 32 * np.finfo(float).eps


def load(path, identifier, prefix, count, size):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        columns = ["Observed probability", *[f"{prefix} {i}" for i in range(1, count + 1)]]
        if (identifier not in fields or len(fields) != len(set(fields))
                or {c for c in fields if c.startswith(prefix + " ")} != set(columns[1:])
                or columns[0] not in fields):
            raise ValueError(f"Incorrect probability columns in {path.name}")
        rows = list(reader)
    ids = [int(r[identifier]) for r in rows]
    if len(ids) != size or len(set(ids)) != size:
        raise ValueError(f"Incorrect number of unique assessments in {path.name}")
    rows = sorted(rows, key=lambda row: int(row[identifier]))
    risks = np.array([[float(r[c]) for c in columns] for r in rows])
    if not (np.isfinite(risks).all() and ((risks >= 0) & (risks <= 1)).all()):
        raise ValueError(f"Probability outside the unit interval in {path.name}")
    return sorted(ids), rows, risks


def pairs(y, risks):
    return risks[y == 1, None, :] - risks[None, y == 0, :]


def scores(signs):
    return (1 + signs.mean(axis=(0, 1))) / 2


def report(group, scope, name, archived, refitted, higher):
    def summarize(values):
        observed, random = values[0], values[1:]
        wins = np.count_nonzero(observed > random if higher else observed < random)
        return observed, random.mean(), int(wins)
    a, b, wins = summarize(archived)
    c, d, newWins = summarize(refitted)
    print(f"{group}, {scope}, {name}: observed {a:.9f} / {c:.9f}, "
          f"mean random {b:.9f} / {d:.9f}, wins {wins} / {newWins} "
          f"(change {newWins-wins:+d}), maximum difference {np.max(np.abs(refitted-archived)):.3g}")


def compare(group, folder):
    title, size, count = groups[group]
    ids, rows, original = load(referenceFolder / (title + ".csv"), "EPITT", "Rewiring", count, size)
    others, unused, rebuilt = load(folder / (group + "Networks.csv"), "Assessment", "Network", count, size)
    if ids != others:
        raise ValueError(f"Assessment identifiers differ for {group}")
    error = np.max(np.abs(original - rebuilt))
    if error > probabilityTolerance:
        raise ValueError(f"Probability difference {error:.8g} exceeds tolerance for {group}")
    print(f"{group}: {size} assessments, {count} random networks, maximum probability difference {error:.8g}")
    outcome = np.array([int(row["Monthly recommendation"]) for row in rows])
    scopes = {"All": np.ones(len(rows), dtype=bool),
              "Direct targets": np.array([r["Direct target"] == "1" for r in rows]),
              "Same event neighbours": np.array([r["Log reports for target neighbours"] != "" for r in rows])}
    for scope, mask in scopes.items():
        y, a, b = outcome[mask], original[mask], rebuilt[mask]
        first, second = pairs(y, a), pairs(y, b)
        signA, signB = np.sign(first), np.sign(second)
        crossed = signA != signB
        if crossed.any() and max(np.abs(first[crossed]).max(), np.abs(second[crossed]).max()) > tieTolerance:
            raise ValueError(f"A positive and negative assessment changed order above machine precision in {group}, {scope}")
        report(group, scope, "Raw AUROC", scores(signA), scores(signB), True)
        # A sensitivity analysis of numerical ties leaves the probabilities for Brier scoring intact.
        tiedA = np.sign(pairs(y, np.round(a, 12)))
        tiedB = np.sign(pairs(y, np.round(b, 12)))
        if not np.array_equal(tiedA, tiedB):
            raise ValueError(f"Pairwise rankings differ at 12 decimal places in {group}, {scope}")
        report(group, scope, "AUROC with ties at 12 decimals", scores(tiedA), scores(tiedB), True)
        lossA = ((a - y[:, None]) ** 2).mean(axis=0)
        lossB = ((b - y[:, None]) ** 2).mean(axis=0)
        report(group, scope, "Brier", lossA, lossB, False)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing all four refitted network tables")
    args = parser.parse_args()
    print("Values are shown in the order archived / refitted.")
    for group in groups:
        compare(group, args.directory)


if __name__ == "__main__":
    run()
