"""Recalculate historical comparisons from the accompanying quarterly records."""

import calendar
from collections import Counter, defaultdict
import csv
from datetime import date
from pathlib import Path
import statistics
import sys
from chemical import refit


source = Path(sys.argv[0]).resolve().parent
output = Path(sys.argv[1]) if len(sys.argv) == 2 else Path("results") / "historical"


def read(name):
    with (source / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, fields, rows):
    output.mkdir(parents=True, exist_ok=True)
    with (output / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(quarter):
    return int(quarter[:4]) * 4 + int(quarter[-1]) - 1


def end(quarter):
    year, month = int(quarter[:4]), 3 * int(quarter[-1])
    return date(year, month, calendar.monthrange(year, month)[1]).isoformat()


def provenance():
    rows = read("Case provenance")
    counts = defaultdict(Counter)
    for row in rows:
        population = row["Population"]
        key = row["Period"], population, row["Capacity"]
        same = int(row["Same case and pair only"])
        known = int(row["Previously known case with new pair only"])
        new = int(row["Any newly seen case"])
        hits = int(row["Observed pairs"])
        require(hits == same + known + new, "Case categories disagree")
        require(number(row["Follow up quarter"]) == number(row["Review quarter"]) + 1,
                "Case follow up falls outside the next quarter")
        counts[key].update({"slots": int(row["Slots"]), "hits": hits,
                            "same": same, "known": known, "new": new})
    results = []
    for key, total in sorted(counts.items()):
        share = total["same"] / total["hits"] if total["hits"] else ""
        results.append([*key, total["slots"], total["hits"], total["same"],
                        total["known"], total["new"], share])
    for period, expected in [("Historical", (73161, 4942)), ("Development", (200284, 12799))]:
        total = counts[period, "All eligible pairs", ""]
        require((total["hits"], total["same"]) == expected, "Unexpected case total")
    write("Case history", ["Period", "Population", "Capacity", "Slots", "Observed pairs",
                           "Same case and pair only", "Old cases with new pair only",
                           "Any newly seen case", "Same case and pair proportion"], results)


def trialCounts(arms, cells, strict):
    def arm(row):
        return (row["Arm title identifier"], row["Arm description identifier"] if strict else "")

    groups = Counter(arm(row) for row in arms)
    values = defaultdict(list)
    for row in cells:
        group = arm(row)
        affected, risk = int(row["Affected"]), int(row["At risk"])
        require(0 <= affected <= risk, "Invalid trial denominator")
        if group[0] != "0" and groups[group] == 1:
            values[group, row["Organ and event identifier"]].append((affected, risk))
    return groups, values


def trials():
    groups, cells = defaultdict(list), defaultdict(list)
    samples = read("Trial sampling")
    ids = [r["Trial"] for r in samples if r["Included"] == "1"]
    require(len(samples) == 190 and len(ids) == 32, "Unexpected registry sample")
    records = read("Trial records")
    require({r["Trial"] for r in records} == set(ids), "Registry dates missing")
    for row in records:
        require(row["Earlier update"] <= "2023-09-20" and
                "2024-10-01" <= row["Later update"] <= "2024-12-31", "Unexpected registry date")
    for table, index in [("Trial arms", groups), ("Trial cells", cells)]:
        for row in read(table):
            index[row["Trial"], row["Record"]].append(row)
    results = []
    for strict in [True, False]:
        totals = Counter()
        for study in ids:
            earlier, old = trialCounts(groups[study, "Earlier"], cells[study, "Earlier"], strict)
            later, new = trialCounts(groups[study, "Later"], cells[study, "Later"], strict)
            shared = {g for g in earlier.keys() & later.keys() if earlier[g] == later[g] == 1}
            positive = {k: v[0] for k, v in new.items() if len(v) == 1 and v[0][0] > 0}
            comparable = {k: v for k, v in positive.items() if k[0] in shared}
            same = sum(old.get(k, []) == [v] for k, v in comparable.items())
            totals.update({"positive": len(positive), "paired": len(comparable), "same": same,
                           "studies": int(bool(comparable)),
                           "unchanged": int(bool(comparable) and same == len(comparable))})
            results.append([study, "Title and description" if strict else "Title",
                            sum(earlier.values()), sum(later.values()),
                            len(shared), len(positive), len(comparable), same])
        expected = (1466, 1109, 1108, 23, 22) if strict else (1466, 1354, 1341, 24, 22)
        require(tuple(totals[k] for k in ["positive", "paired", "same", "studies", "unchanged"])
                == expected, "Registry records disagree with the paired comparison")
    write("Registry comparison", ["Trial", "Arm matching", "Earlier arms", "Later arms",
                                  "Shared arms", "Positive cells", "Comparable cells",
                                  "Identical counts"], results)


def labels():
    rows = read("US label review")
    require(len({r["Assessment"] for r in rows}) == len(rows) == 440,
            "Regulatory assessment identifiers disagree")
    counts = []
    for history, rule, expected in [
        ("Matched approval history", "Retrospectively retrieved", [440, 205, 193, 177, 38, 2]),
        ("History public at review", "Public at review", [440, 205, 15, 11, 2, 0]),
    ]:
        sample = list(rows)
        current = [len(sample)]
        for field in ["Approved", history, "Adequate documents", "No named risk at baseline",
                      "New named risk by catalog date"]:
            sample = [r for r in sample if r[field] == "1"]
            current.append(len(sample))
        require(current == expected, "US label review counts differ")
        for stage, count in zip(["All assessments", "Approved", "History available",
                                 "Adequate documents", "Risk absent", "New named risk"], current):
            counts.append([rule, stage, count])
    sensitivity = sum(int(r["New named risk by document date"]) for r in rows)
    require(sensitivity == 6, "US document date comparison differs")
    counts.append(["Other document date", "New named risk", sensitivity])
    write("US review counts", ["History requirement", "Review stage", "Assessments"], counts)


def detections():
    first, last = "2016Q4", "2022Q2"
    bounds = defaultdict(list)
    for r in read("Ingredient eligibility"):
        if first <= r["Quarter"] <= last and r["Latest cases"] and 500 <= int(r["Latest cases"]) <= 5000:
            bounds[r["Ingredient"]].append(r["Quarter"])
    for quarters in bounds.values():
        quarters.sort()
    records = read("Detection quarters")
    require(len(records) == 28239, "Chemical reference panel size differs")
    order = {}
    leads, projected, origin, delayed = [], [], [], []
    counts = Counter()
    for r in records:
        order[r["Event code"]] = int(r["Event order"])
        chemical, reference = r["Published chemical quarter"], r["Published reference quarter"]
        if chemical and reference:
            leads.append(number(reference) - number(chemical))
        quarters = bounds[r["Ingredient"]]
        if first <= chemical <= last:
            earliest = next((q for q in quarters if q >= chemical), "")
            if not earliest:
                counts["No eligible quarter"] += 1
            elif earliest == chemical:
                counts["Already eligible"] += 1
            else:
                counts["Eligible later"] += 1
                delayed.append(number(earliest) - number(chemical))
            if first <= reference <= last:
                other = next((q for q in quarters if q >= reference), "")
                require((earliest, other) == (r["Eligible chemical quarter"], r["Eligible reference quarter"]),
                        "A projected first detection disagrees with the ingredient count")
                counts["Published dates both in window"] += 1
                if earliest and other:
                    origin.append(number(reference) - number(chemical))
                    projected.append(number(other) - number(earliest))
    counts.update({"Panel": len(records), "Both published dates": len(leads),
                   "Chemical earlier": sum(d > 0 for d in leads),
                   "Reference earlier": sum(d < 0 for d in leads),
                   "Same quarter": sum(d == 0 for d in leads),
                   "Median published lead": statistics.median(leads),
                   "Both projected dates": len(projected),
                   "Median published lead for projectable pairs": statistics.median(origin),
                   "Median eligible lead for projectable pairs": statistics.median(projected),
                   "Median delay for later eligibility": statistics.median(delayed)})
    require(tuple(counts[k] for k in ["Both published dates", "Chemical earlier", "Reference earlier",
                                      "Same quarter", "Both projected dates", "Already eligible",
                                      "Eligible later", "No eligible quarter", "Published dates both in window"])
            == (7155, 4205, 115, 2835, 1990, 2805, 2806, 2826, 3025), "Detection totals differ")
    write("Detection timing", ["Measure", "Value"], sorted(counts.items()))
    return order


def rankedYield(ranked, capacity, scores, truth):
    boundary = scores[ranked[capacity - 1]]
    certain = [p for p in ranked if scores[p] < boundary]
    tied = [p for p in ranked if scores[p] == boundary]
    remaining = capacity - len(certain)
    for i, field in enumerate(["Any report", "New case and pair", "Newly seen case", "Regulatory action"]):
        fixed = sum(truth[p][i] for p in ranked[:capacity])
        base = sum(truth[p][i] for p in certain)
        possible = sum(truth[p][i] for p in tied)
        yield [field, fixed, base + remaining * possible / len(tied),
               base + max(0, remaining - len(tied) + possible), base + min(remaining, possible)]


def forecasts(order):
    years = ["2022Q1", "2022Q2", "2022Q3", "2022Q4"]
    releases = read("Report releases")
    require([r["Review quarter"] for r in releases] == years and all(
        r["Public date"] <= end(r["Review quarter"]) and
        number(r["Review quarter"]) == number(r["Source quarter"]) + 1 for r in releases),
        "Source publication date exceeds forecast date")
    decisions = defaultdict(list)
    for r in read("Regulatory actions"):
        decisions[r["Ingredient"], r["Event code"]].append(r["Public date"])
    truth = defaultdict(dict)
    for r in read("Case outcomes"):
        q = r["Review quarter"]
        pair = r["Ingredient"], r["Event code"]
        require(number(r["Follow up quarter"]) == number(q) + 1, "Follow up date mismatch")
        now = end(q)
        horizon = str(int(q[:4]) + 1) + now[4:]
        action = any(now < d <= horizon for d in decisions[pair])
        values = [int(r[f]) for f in ["Reports", "New case and pair memberships", "Newly seen cases"]]
        require(values[0] >= values[1] >= values[2] >= 0, "Case outcome categories disagree")
        require(pair not in truth[q], "Repeated outcome")
        truth[q][pair] = [v > 0 for v in values] + [action]
    frame = defaultdict(dict)
    for r in read("Chemical forecasts"):
        q, mode = r["Review quarter"], r["Report counting"]
        pair = r["Ingredient"], r["Event code"]
        score, exposed, matched = float(r["Chemical posterior"]), int(r["Exposed reports"]), int(r["Matched exposed events"])
        require(pair in truth[q] and 0 <= score <= 1 and 0 < matched <= exposed <= 5000,
                "Forecast outside its risk set")
        for requirement in ["Study end population", "Current eligibility"]:
            if requirement == "Current eligibility" and exposed < 500:
                continue
            frame[q, mode, requirement, "Chemical posterior"][pair] = (score,)
            if mode == "Latest cases" and requirement == "Current eligibility":
                margin = int(r["Reports naming event"])
                require(matched <= margin, "Marginal event count too small")
                frame[q, mode, requirement, "Report popularity"][pair] = (-exposed * margin,)
                frame[q, mode, requirement, "Pair frequency"][pair] = (-matched, -exposed)
    results = []
    for key, scores in sorted(frame.items()):
        q, mode, requirement, method = key
        ranked = sorted(scores, key=lambda p: (scores[p], p[0], order[p[1]]))
        for capacity in (20, 50, 100):
            for result in rankedYield(ranked, capacity, scores, truth[q]):
                results.append([*key, capacity, len(ranked), *result])
    write("Quarterly ranking yields", ["Review quarter", "Report counting", "Population", "Method",
                                        "Capacity", "Eligible pairs", "Outcome", "Selected with outcome",
                                        "Expected at tied boundary", "Minimum at tied boundary",
                                        "Maximum at tied boundary"], results)
    tests = [("Quarterly reports", "Study end population", "Chemical posterior", [20, 46, 95]),
             ("Latest cases", "Current eligibility", "Chemical posterior", [29, 117, 264]),
             ("Latest cases", "Current eligibility", "Report popularity", [60, 148, 297]),
             ("Latest cases", "Current eligibility", "Pair frequency", [60, 150, 300])]
    for mode, population, method, expected in tests:
        observed = [sum(r[7] for r in results if r[0] in years[:3] and r[1:5] == [mode, population, method, k]
                        and r[6] == "Newly seen case") for k in (20, 50, 100)]
        require(observed == expected, "Unexpected new case yield for " + method)


provenance()
trials()
labels()
forecasts(detections())
refit(source, write)
print("Historical comparisons verified.")
