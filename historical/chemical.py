"""Calculate chemical posteriors from matched counts and the 25 dated neighbours."""

from functools import cache
from pathlib import Path
import csv
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, betainc, digamma


@cache
def prior(events, totals):
    x = np.array(events, dtype=float)
    n = np.array(totals, dtype=float)
    lower, upper = math.log(0.001), math.log(100)
    bounds = [(lower, upper), (lower, upper)]

    def objective(z):
        a, b = np.exp(z)
        value = -(betaln(a + x, b + n - x) - betaln(a, b)).sum()
        common = digamma(a + b) - digamma(a + b + n)
        slope = np.array([-(common + digamma(a + x) - digamma(a)).sum() * a,
                          -(common + digamma(b + n - x) - digamma(b)).sum() * b])
        return value, slope

    fit = minimize(objective, [0.0, 0.0], jac=True, bounds=bounds, method="L-BFGS-B",
                   options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 160})
    gradient = objective(fit.x)[1]
    gradient[(fit.x <= lower + 1e-8) & (gradient > 0)] = 0
    gradient[(fit.x >= upper - 1e-8) & (gradient < 0)] = 0
    if not fit.success or max(abs(gradient)) > 2e-5:
        other = minimize(lambda z: objective(z)[0], [0.0, 0.0], bounds=bounds, method="Nelder-Mead",
                         options={"xatol": 1e-8, "fatol": 1e-11, "maxiter": 1000})
        if not other.success:
            raise ArithmeticError("Chemical prior did not converge")
        if other.fun < fit.fun:
            fit = other
    return np.exp(fit.x)


def refit(source, write):
    with (Path(source) / "Chemical evidence.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    estimates = []
    for r in rows:
        x, n, c, nc = [int(r[k]) for k in ["Exposed events", "Exposed total", "Control events", "Control total"]]
        events = tuple(map(int, r["Neighbour events"].split()))
        totals = tuple(map(int, r["Neighbour totals"].split()))
        neighbours = r["Neighbour ingredients"].split()
        if not (0 < x <= n and 0 <= c <= nc and nc > 0 and
                len(events) == len(totals) == len(set(neighbours)) == len(neighbours) == 25 and
                all(0 <= hit <= size for hit, size in zip(events, totals))):
            raise ValueError("Invalid chemical peer or matched counts")
        p = 0.0
        if c:
            a, b = prior(events, totals)
            p = float(betainc(a + x, b + n - x, c / nc))
        estimates.append([r["Review quarter"], r["Ingredient"], r["Event code"], r["Report counting"], p,
                          float(r["Independent posterior"]), float(r["Reference posterior"])])
    if len(estimates) != 13807 or not all(0 <= r[4] <= 1 for r in estimates):
        raise ValueError("Unexpected number or range of chemical posteriors")
    write("Chemical refits", ["Review quarter", "Ingredient", "Event code", "Report counting",
                              "Recalculated posterior", "Archived independent posterior",
                              "Archived reference posterior"], estimates)
    primary = {tuple(r[:4]): r[6] for r in estimates}
    with (Path(source) / "Chemical forecasts.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in ["Review quarter", "Ingredient", "Event code", "Report counting"])
            if primary[key] != float(row["Chemical posterior"]):
                raise ValueError("Ranking posterior differs from the archived reference fit")
    summary = []
    for name, subset in [("First three quarters", [r for r in estimates if r[0] != "2022Q4"]),
                         ("Fourth quarter", [r for r in estimates if r[0] == "2022Q4"])]:
        for i, method in [(5, "Independent fit"), (6, "Reference fit")]:
            errors = [abs(r[4] - r[i]) for r in subset]
            disagreement = sum((r[4] < 0.05) != (r[i] < 0.05) for r in subset)
            if method == "Independent fit" and (max(errors) > 1e-6 or disagreement):
                raise ValueError("Independent posterior outside the reference tolerance")
            summary.append([name, method, len(subset), float(np.median(errors)), max(errors),
                            sum(d > 0.001 for d in errors), disagreement])
    write("Chemical solver comparison", ["Period", "Archived method", "Posteriors", "Median absolute difference",
                                         "Maximum absolute difference", "Differences above 0.001",
                                         "Threshold disagreements"], summary)
