"""Quarterly prediction, signal selection and review of regulatory outcomes."""
import calendar
import csv
import math
from collections import defaultdict
from datetime import date
from pathlib import Path


models = ('M0', 'ROUTE', 'M1', 'M2', 'M3')
capacities = (3, 5)
cutoffs = (.10, .20, .30, .40, .50)
scoreFields = ('EPITT', 'Review date', 'Model', 'Probability', 'Evidence cutoff')


def readTable(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f'Missing or repeated column name in {path.name}')
        return list(reader)


def saveTable(path, rows, columns=None):
    rows = list(rows)
    if columns is None:
        if not rows:
            raise ValueError('Column names are required for an empty table')
        columns = list(rows[0])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def isoDate(value):
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError(f'Expected a date in YYYY-MM-DD format: {value}')
    return parsed


def bySignal(rows):
    indexed = {r['EPITT']: r for r in rows}
    if len(indexed) != len(rows) or '' in indexed:
        raise ValueError('Repeated or missing EPITT number')
    return indexed


def readStudy(root):
    directory = root / 'data'
    predictors = bySignal(readTable(directory / 'Predictors.csv'))
    labels = bySignal(readTable(directory / 'Assessments.csv'))
    terms = readTable(directory / 'ModelInputs.csv')
    ties = bySignal(readTable(directory / 'TieOrder.csv'))
    if not predictors.keys() == labels.keys() == ties.keys() or len(predictors) != 440:
        raise ValueError('The study tables must describe the same 440 assessments')
    names = {'EPITT', 'Review date', 'Drug class', 'Drug class date'}
    for t in terms:
        names.update(t[k] for k in ('Predictor', 'Public date column', 'Measurement column'))
    for signal, row in predictors.items():
        if set(row) != names:
            raise ValueError('The predictor columns do not match the study specification')
        today = isoDate(row['Review date'])
        if today.month % 3 or today.day != calendar.monthrange(today.year, today.month)[1]:
            raise ValueError(f'Review date is not the end of a quarter: {signal}')
        label = labels[signal]
        if set(label) != {'EPITT', 'Review date', 'Follow-up end', 'Monthly recommendation'}:
            raise ValueError('Unexpected columns in the primary outcome table')
        if (label['Review date'] != row['Review date'] or
                isoDate(label['Follow-up end']) != today.replace(year=today.year + 1) or
                label['Monthly recommendation'] not in ('0', '1')):
            raise ValueError(f'Invalid review window or outcome: {signal}')
        for key in [n for n in row if n.endswith(' date')]:
            if row[key] and isoDate(row[key]) > today:
                raise ValueError(f'Evidence appeared after the review date: {signal}, {key}')
        for t in terms:
            value = row[t['Predictor']]
            if value and (not math.isfinite(float(value)) or not row[t['Public date column']]):
                raise ValueError(f'Invalid or undated observation: {signal}, {t["Predictor"]}')
            if row[t['Measurement column']] not in ('True', 'False'):
                raise ValueError(f'Invalid measurement indicator: {signal}')
    splitRows = readTable(directory / 'QuarterSplits.csv')
    quarters = sorted({r['Review date'] for r in predictors.values() if r['Review date'] >= '2021-01-01'})
    observed = [(r['Quarter end'], r['EPITT'], r['Role']) for r in splitRows]
    expected = {(q, signal, 'train' if r['Follow-up end'] <= q else 'test')
                for q in quarters for signal, r in labels.items()
                if r['Follow-up end'] <= q or r['Review date'] == q}
    if len(quarters) != 12 or len(observed) != len(expected) or set(observed) != expected:
        raise ValueError('Quarter assignments do not match the outcome windows')
    if len({r['Tie order'] for r in ties.values()}) != len(ties):
        raise ValueError('The tie ordering contains duplicate keys')
    return predictors, labels, terms, quarters, {k: r['Tie order'] for k, r in ties.items()}


def fold(predictors, labels, quarter):
    training = [r for k, r in predictors.items() if labels[k]['Follow-up end'] <= quarter]
    outcomes = [int(labels[r['EPITT']]['Monthly recommendation']) for r in training]
    test = [r for r in predictors.values() if r['Review date'] == quarter]
    return training, outcomes, test


def fitModels(predictors, labels, terms, quarters):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    blocks = ['Regulatory history', 'Drug age', 'FAERS', 'ATC', 'Chemical similarity', 'Human targets']
    stages = [('REG', blocks[:1]), ('M1', blocks[1:3]), ('M2', blocks[3:5]), ('M3', blocks[5:])]
    for q in quarters:
        train, target, test = fold(predictors, labels, q)
        y = np.array(target, dtype=float)
        scores = {'M0': np.repeat(y.mean(), len(test)), 'ROUTE': np.zeros(len(test))}
        def route(row):
            return row['Further information requested'] == '1' and row['Periodic safety review'] == '0'
        trainRoute = np.array([route(r) for r in train])
        testRoute = np.array([route(r) for r in test])
        for group in (False, True):
            subset = y[trainRoute == group]
            scores['ROUTE'][testRoute == group] = (subset.sum() + .5) / (len(subset) + 1)
        trainColumns = []
        testColumns = []
        previous = 'M0'
        for model, added in stages:
            available = False
            for t in terms:
                if t['Source'] not in added:
                    continue
                name = t['Predictor']
                a = np.array([float(r[name]) if r[name] else np.nan for r in train])
                b = np.array([float(r[name]) if r[name] else np.nan for r in test])
                known = np.isfinite(a)
                if not known.any():
                    continue
                median = np.median(a[known])
                columns = [(np.where(known, a, median), np.where(np.isfinite(b), b, median)),
                           ((~known).astype(float), (~np.isfinite(b)).astype(float))]
                for index, (u, v) in enumerate(columns):
                    scale = u.std()
                    if scale <= 1e-12:
                        continue
                    trainColumns.append((u - u.mean()) / scale)
                    testColumns.append((v - u.mean()) / scale)
                    measured = any(r[t['Measurement column']] == 'True' for r in test)
                    if measured or (index == 0 and np.isfinite(b).any()):
                        available = True
            if available:
                x = np.column_stack([np.ones(len(train)), *trainColumns])
                new = np.column_stack(testColumns)
                def loss(beta):
                    z = x @ beta
                    value = np.logaddexp(0, z).sum() - y @ z + .5 * (beta[1:] @ beta[1:])
                    gradient = x.T @ (expit(z) - y)
                    gradient[1:] += beta[1:]
                    return value, gradient
                initial = np.zeros(x.shape[1])
                initial[0] = np.log(y.mean() / (1 - y.mean()))
                fitted = minimize(loss, initial, jac=True, method='L-BFGS-B',
                                  options={'maxiter': 2000, 'ftol': 1e-12, 'gtol': 1e-8})
                if not fitted.success:
                    raise RuntimeError(f'Regression did not converge for {q} {model}: {fitted.message}')
                scores[model] = expit(fitted.x[0] + new @ fitted.x[1:])
            else:
                scores[model] = scores[previous].copy()
            previous = model
        for index, r in enumerate(test):
            for model in models:
                yield dict(zip(scoreFields, [r['EPITT'], q, model, float(scores[model][index]), q]))


def orderSignals(group, ties, capacity):
    group = sorted(group, key=lambda r: (-r['p'], ties[r['EPITT']]))
    slots = min(capacity, len(group))
    boundary = group[slots - 1]['p']
    above = sum(r['p'] > boundary for r in group)
    count = sum(r['p'] == boundary for r in group)
    for rank, r in enumerate(group, 1):
        if r['p'] == boundary:
            chance = (slots - above) / count
        else:
            chance = float(r['p'] > boundary)
        yield r, rank, chance


def discrimination(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['p']].append(row['y'])
    positive = sum(r['y'] for r in rows)
    negative = len(rows) - positive
    tp = fp = 0
    balanced = precision = 0.
    for p in sorted(groups, reverse=True):
        cases = sum(groups[p])
        controls = len(groups[p]) - cases
        tp += cases
        fp += controls
        balanced += cases * (negative - fp + .5 * controls)
        precision += cases * tp / (tp + fp)
    return balanced, positive * negative, precision / positive if positive else None


def evaluate(predictions, labels, quarters, ties):
    expected = {i for i, r in labels.items() if r['Review date'] in quarters}
    if len(expected) != 147:
        raise ValueError('The evaluation requires 147 distinct test assessments')
    scores = defaultdict(dict)
    for r in predictions:
        if set(r) != set(scoreFields):
            raise ValueError('Missing or extra prediction fields')
        i, q, m = r['EPITT'], r['Review date'], r['Model']
        if not m.strip() or i not in expected or i in scores[m] or labels[i]['Review date'] != q:
            raise ValueError(f'Invalid or repeated prediction: {i}, {m}, {q}')
        p = float(r['Probability'])
        if not math.isfinite(p) or not 0 <= p <= 1 or isoDate(r['Evidence cutoff']) > isoDate(q):
            raise ValueError(f'Invalid probability or evidence date: {i}, {m}')
        scores[m][i] = {'EPITT': i, 'Quarter': q, 'p': p, 'y': int(labels[i]['Monthly recommendation'])}
    if not scores:
        raise ValueError('A prediction table must contain at least one model')
    results = {k: [] for k in ('Performance', 'QuarterlyCapacity', 'DecisionCurve', 'Allocation')}
    for m, keyed in scores.items():
        if keyed.keys() != expected:
            raise ValueError(f'Missing test predictions for {m}')
        rows = list(keyed.values())
        n = len(rows)
        pos = sum(r['y'] for r in rows)
        groups = [[r for r in rows if r['Quarter'] == q] for q in quarters]
        c, pairs, ap = discrimination(rows)
        quarterly = [discrimination(g) for g in groups]
        results['Performance'].append({
            'Model': m, 'Assessments': n, 'Monthly recommendations': pos, 'Quarters': len(groups),
            'AUROC': c / pairs, 'Within-quarter AUROC': sum(z[0] for z in quarterly) / sum(z[1] for z in quarterly),
            'Average precision': ap, 'Brier score': math.fsum((r['p'] - r['y'])**2 for r in rows) / n})
        for k in capacities:
            fixed = slots = 0
            expectedCaptures = 0.
            for group in groups:
                slots += min(k, len(group))
                for r, rank, weight in orderSignals(group, ties, k):
                    selected = int(rank <= k)
                    fixed += selected * r['y']
                    expectedCaptures += weight * r['y']
                    results['Allocation'].append({'Model': m, 'Review capacity': k, 'Review date': r['Quarter'],
                        'EPITT': r['EPITT'], 'Rank': rank, 'Selected': selected, 'Selection probability': weight})
            results['QuarterlyCapacity'].append({'Model': m, 'Review capacity': k, 'Slots': slots,
                'Expected captures': expectedCaptures, 'Fixed captures': fixed})
        for t in cutoffs:
            chosen = [r for r in rows if r['p'] >= t]
            tp = sum(r['y'] for r in chosen)
            fp = len(chosen) - tp
            results['DecisionCurve'].append({'Model': m, 'Probability threshold': t, 'Selected': len(chosen),
                'True positives': tp, 'False positives': fp, 'Net benefit': (tp - fp * t / (1-t)) / n,
                'Review all': (pos - (n-pos) * t / (1-t)) / n, 'Review none': 0.})
    return results


def otherProcedures(root, allocation):
    weights = defaultdict(dict)
    for r in allocation:
        weights[int(r['Review capacity']), r['Model']][r['EPITT']] = r['Selection probability']
    test = set(next(iter(weights.values())))
    outcomes = readTable(root / 'evidence' / 'DocumentedOutcomes.csv')
    monthly = {r['EPITT'] for r in outcomes if r['EPITT'] in test and r['Monthly recommendation'] == '1'}
    referral = readTable(root / 'evidence' / 'ReferralReview.csv')
    capture, bounds = [], []
    scenarios = [('Review of 35 referrals', [r for r in referral if r['Referral group'] == 'Original periodic-review referral set']),
                 ('Review of 37 referrals', referral)]
    for name, records in scenarios:
        added = {r['EPITT'] for r in records if r['Status'] == 'Confirmed revision'}
        unknown = {r['EPITT'] for r in records if r['Status'] == 'Inconclusive documents'}
        known = monthly | added
        for (k, m), w in weights.items():
            main = math.fsum(w[i] for i in monthly)
            extra = math.fsum(w[i] for i in added)
            capture.append({'Scenario': name, 'Review capacity': k, 'Model': m, 'Additional confirmed revisions': len(added),
                'Monthly captures': main, 'Additional captures': extra, 'Total captures': main + extra})
        for k in capacities:
            for new, old in [('M3', 'M2'), ('M2', 'M1'), ('M1', 'M0')]:
                if (k, new) not in weights or (k, old) not in weights:
                    continue
                difference = {i: weights[k, new][i] - weights[k, old][i] for i in test}
                observed = math.fsum(difference[i] for i in known)
                for scope, unresolved in [('narrow', unknown), ('wide', test - known)]:
                    bounds.append({'Scenario': name, 'Review capacity': k, 'Comparison': new + '-' + old, 'Scope': scope,
                        'Documented revisions': len(known), 'Additional confirmed revisions': len(added),
                        'Uncertain outcomes': len(unresolved), 'Different selection probability among uncertain outcomes':
                           sum(difference[i] != 0 for i in unresolved), 'Observed difference': observed,
                        'Lower bound': observed + math.fsum(min(0, difference[i]) for i in unresolved),
                        'Upper bound': observed + math.fsum(max(0, difference[i]) for i in unresolved)})
    return {'AuditCaptures': capture, 'AuditBounds': bounds}
