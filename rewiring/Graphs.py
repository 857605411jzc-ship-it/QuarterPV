"""Reconstruct degree-preserving drug–protein networks and their quarterly model fits."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

folder = Path(__file__).resolve().parent
experiments = {
    "Full": ("Full", 20261203, 100, 200),
    "Extended": ("Full", 5540917, 200, 40),
    "Strict": ("Strict", 20261203, 100, 200),
    "Index": ("Index", 20261203, 100, 200),
}


class Graph:
    def __init__(self, edges):
        self.medicine = np.asarray(edges["medicine"], dtype=np.int32)
        self.protein = np.asarray(edges["protein"], dtype=np.int32)
        self.degrees = np.bincount(self.medicine)
        self.proteinDegrees = np.bincount(self.protein)
        self.starts = np.r_[0, np.cumsum(self.degrees)[:-1]]
        self.size = len(self.degrees)
        self.original = np.zeros((self.size, len(self.proteinDegrees)), dtype=bool)
        self.original[self.medicine, self.protein] = True
        if (np.any(np.diff(self.medicine) < 0) or np.any(self.degrees == 0)
                or int(self.original.sum()) != len(self.medicine)):
            raise ValueError("The edge list must be simple and grouped by medicine")

    def exchange(self, random, sweeps):
        matrix = self.original.copy()
        proteins = self.protein.copy()
        for sweep in range(sweeps):
            # Disjoint pairs can exchange edges in parallel without changing either degree.
            order = random.permutation(self.size)[:2 * (self.size // 2)]
            first, second = order[::2], order[1::2]
            edges = self.starts + np.floor(random.random(self.size) * self.degrees).astype(int)
            left, right = edges[first], edges[second]
            one, two = proteins[left], proteins[right]
            allowed = ~(matrix[first, two] | matrix[second, one])
            a, b = first[allowed], second[allowed]
            x, y = one[allowed], two[allowed]
            matrix[a, x] = False
            matrix[b, y] = False
            matrix[a, y] = True
            matrix[b, x] = True
            proteins[left[allowed]] = y
            proteins[right[allowed]] = x
        if not (np.array_equal(matrix.sum(axis=0), self.proteinDegrees)
                and np.array_equal(matrix.sum(axis=1), self.degrees)):
            raise ValueError("Degree margins changed")
        return matrix

    def score(self, item, matrix):
        # Take the largest Jaccard overlap for each neighbour, then weight its case count.
        neighbours = item["neighbour"]
        weights = np.zeros(len(item["counts"]))
        for medicine in item["medicine"]:
            shared = matrix[:, np.flatnonzero(matrix[medicine])].sum(axis=1)[neighbours]
            overlap = shared / (self.degrees[neighbours] + self.degrees[medicine] - shared)
            np.maximum.at(weights, item["group"], overlap)
        if weights.sum() == 0:
            return np.nan
        return float(weights @ np.log1p(item["counts"]) / weights.sum())


def fitQuarter(inputs, outcomes, mature, test, measured, parent):
    # Medians, scales and regression coefficients use only completed follow-up windows.
    trainTerms, testTerms = [], []
    targetAvailable = False
    for j in range(inputs.shape[1]):
        a, b = inputs[mature, j], inputs[test, j]
        known, current = np.isfinite(a), np.isfinite(b)
        if not known.any():
            continue
        median = np.median(a[known])
        pairs = ((np.where(known, a, median), np.where(current, b, median)),
                 ((~known).astype(float), (~current).astype(float)))
        for kind, (x, z) in enumerate(pairs):
            deviation = x.std()
            if deviation > 1e-12:
                trainTerms.append((x - x.mean()) / deviation)
                testTerms.append((z - x.mean()) / deviation)
                if j >= inputs.shape[1] - 2 and (measured[test].any() or (kind == 0 and current.any())):
                    targetAvailable = True
    if not targetAvailable:
        # Use the parent probability if this quarter has no estimable target information.
        return parent[test]
    train = np.column_stack([np.ones(len(mature)), *trainTerms])
    future = np.column_stack(testTerms)
    y = outcomes[mature]

    def ridge(parameters):
        linear = train @ parameters
        slopes = parameters[1:]
        loss = np.logaddexp(0, linear).sum() - y @ linear + 0.5 * (slopes @ slopes)
        gradient = train.T @ (expit(linear) - y)
        gradient[1:] += slopes
        return loss, gradient

    initial = np.zeros(train.shape[1])
    initial[0] = np.log(y.mean() / (1 - y.mean()))
    model = minimize(ridge, initial, jac=True, method="L-BFGS-B",
                     options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8})
    if not model.success:
        raise ValueError(model.message)
    return expit(model.x[0] + future @ model.x[1:])


class Study:
    def __init__(self, group):
        with (folder / (group + "Items.csv")).open(newline="", encoding="utf-8") as stream:
            table = list(csv.reader(stream))
        rows = table[1:]
        self.ids = np.array([int(r[0]) for r in rows])
        self.index = {item: i for i, item in enumerate(self.ids)}
        quarters = np.array([r[1] for r in rows])
        horizons = np.array([r[2] for r in rows])
        self.outcomes = np.array([int(r[3]) for r in rows],dtype=float)
        self.measured = np.array([bool(int(r[4])) for r in rows])
        self.parent = np.array([float(r[5]) if r[5] else np.nan for r in rows])
        self.inputs = np.array([[float(v) if v else np.nan for v in r[6:]] for r in rows])
        self.folds = [(np.flatnonzero(horizons <= q), np.flatnonzero(quarters == q))
                      for q in sorted(set(quarters[np.isfinite(self.parent)]))]
        for mature, test in self.folds:
            day = quarters[test[0]]
            if (not len(mature) or np.any(quarters[mature] >= day)
                    or np.any(horizons[test] <= day)):
                raise ValueError("Invalid follow-up or training window")
        self.test = np.concatenate([test for mature, test in self.folds])
        self.releases = json.loads((folder / (group + "Neighbours.json")).read_text())
        allGraphs = json.loads((folder / "Graphs.json").read_text())
        self.graphs = {key: Graph(allGraphs[key]) for key in {r["graph"] for r in self.releases.values()}}
        scored = [r["assessment"] for release in self.releases.values()
                  for quarter in release["quarters"].values() for r in quarter]
        known = self.ids[np.isfinite(self.inputs[:, -1])]
        if len(set(scored)) != len(scored) or set(scored) != set(known):
            raise ValueError("Neighbour observations differ from the target measurement set")

    def predictions(self, replicate, seed, sweeps):
        inputs = self.inputs.copy()
        for release in self.releases.values():
            key = release["graph"]
            graph = self.graphs[key]
            quarters = release["quarters"]
            pending = set(quarters)
            random = np.random.default_rng([seed, replicate, int(key)])
            # For each quarter accept the first graph covering all originally measured items.
            # This conditions the comparison on the historical pattern of missing values.
            for attempt in range(10000):
                matrix = graph.original if replicate == 0 else graph.exchange(random, sweeps)
                for quarter in sorted(pending):
                    values = [(self.index[r["assessment"]], graph.score(r, matrix)) for r in quarters[quarter]]
                    if all(np.isfinite(value) for row, value in values):
                        for row, value in values:
                            inputs[row, -1] = value
                        pending.remove(quarter)
                if not pending:
                    break
            if pending:
                raise ValueError("No matched network within the draw limit")
        return np.concatenate([fitQuarter(inputs, self.outcomes, mature, test, self.measured, self.parent)
                               for mature, test in self.folds])


def prepare(group):
    global study
    study = Study(group)


def predict(task):
    replicate, seed, sweeps = task
    with threadpool_limits(limits=1):
        return study.predictions(replicate, seed, sweeps)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=experiments, default="Full")
    parser.add_argument("--count", type=int, help="Number of random networks")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    group, seed, sweeps, maximum = experiments[args.group]
    count = maximum if args.count is None else args.count
    if not 0 <= count <= maximum or args.workers < 1:
        parser.error("Invalid count or number of workers")
    reference = Study(group)
    tasks = [(number, seed, sweeps) for number in range(count + 1)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=prepare, initargs=(group,)) as pool:
        risks = np.array(list(pool.map(predict, tasks))).T
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / (args.group + "Networks.csv")
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Assessment", "Observed probability", *[f"Network {j}" for j in range(1, count + 1)]])
        for item, predictions in zip(reference.ids[reference.test], risks):
            writer.writerow([item, *predictions])
    print(f"{len(risks)} assessments, {count} random networks: {destination}")


if __name__ == "__main__":
    run()
