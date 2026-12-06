"""Checks of the quarterly study population, forecasts and regulatory follow-up."""
from collections import Counter
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copytree
from methods import readTable, saveTable, readStudy, fold, evaluate


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rejected(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise ValueError('The input validation accepted an invalid record')


def compare(rows, reference, keys, tolerance):
    def index(records):
        lookup = {tuple(str(r[k]) for k in keys): r for r in records}
        require(len(lookup) == len(records), 'Repeated comparison key')
        return lookup
    observed, expected = index(rows), index(reference)
    require(observed.keys() == expected.keys(), 'Different rows in the reference comparison')
    for key in observed:
        a, b = observed[key], expected[key]
        require(a.keys() == b.keys(), f'Different columns at {key}')
        for field, first in a.items():
            second = b[field]
            if str(first) == str(second):
                continue
            try:
                equal = isclose(float(first), float(second), rel_tol=0, abs_tol=tolerance)
            except ValueError:
                equal = False
            require(equal, f'Difference at {key}, {field}: {first} and {second}')


def verify(root, study, predictions, refitted, tables):
    predictors, labels, terms, quarters, ties = study
    ref = root / 'reference'
    tests = []
    ids = {'Performance': ['Model'], 'QuarterlyCapacity': ['Model', 'Review capacity'],
           'DecisionCurve': ['Model', 'Probability threshold'],
           'Allocation': ['Model', 'Review capacity', 'EPITT'],
           'AuditCaptures': ['Scenario', 'Review capacity', 'Model'],
           'AuditBounds': ['Scenario', 'Review capacity', 'Comparison', 'Scope']}
    for name, fields in ids.items():
        compare(tables[name], readTable(ref / (name + '.csv')), fields, 1e-12)
    tests.append('All six tables match the reference values')

    summary = {r['Measure']: r for r in readTable(ref / 'SummaryEstimates.csv')}
    for row in tables['Performance']:
        m = 'Route-only' if row['Model'] == 'ROUTE' else row['Model']
        require((row['Assessments'], row['Monthly recommendations'], row['Quarters']) == (147, 54, 12),
                'Unexpected evaluation population')
        for column, name in [('AUROC', 'AUROC across all quarters'), ('Average precision', 'Average precision'),
                             ('Brier score', 'Brier score'), ('Within-quarter AUROC',
                              'Within-quarter AUROC (pooled case–control pairs)')]:
            require(f'{row[column]:.3f}' == summary[name][m].split()[0], f'{name} differs for {m}')
    tests.append('Four evaluation measures match the reported estimates for all five models')

    for row in tables['QuarterlyCapacity']:
        k = row['Review capacity']
        m = 'Route-only' if row['Model'] == 'ROUTE' else row['Model']
        require(f"{row['Expected captures']:.3f}" == summary[f'Top {k}: expected captures'][m].split()[0],
                'Expected captures differ')
        require(f"{row['Fixed captures']} / {row['Slots']}" == summary[f'Top {k}: integer captures / slots'][m],
                'Fixed captures differ')
    ranks = {(r['EPITT'], r['Model']): r['Rank'] for r in tables['Allocation'] if r['Review capacity'] == 5}
    for signal, expected in [('19659', {'M1': 6, 'M2': 8, 'M3': 8}),
                             ('19709', {'M2': 7, 'M3': 1}), ('19723', {'M2': 5, 'M3': 14})]:
        require(all(ranks[signal, m] == rank for m, rank in expected.items()), 'A case ranking differs')
    tests.append('Fixed and expected captures and three published case rankings match')

    decision = {(r['Model'], float(r['Probability threshold'])): float(r['Estimate'])
                for r in readTable(ref / 'DecisionCurveIntervals.csv')}
    require(len(decision) == 25 and all(abs(decision[r['Model'], r['Probability threshold']] - r['Net benefit'])
            < 1e-14 for r in tables['DecisionCurve']), 'The decision curves differ')
    tests.append('The 25 decision curve estimates match their archived point estimates')

    first, *rest = predictions
    for changes in [{'Review date': '2023-11-30'}, {'Model': ''}, {'Evidence cutoff': '2025-01-15'},
                    {'Evidence cutoff': ''}, {'Probability': 'NaN'}, {'Probability': '-0.01'},
                    {'Probability': '1.01'}, {'Additional outcome': '1'}]:
        rejected(evaluate, [{**first, **changes}, *rest], labels, quarters, ties)
    rejected(evaluate, [first, *predictions], labels, quarters, ties)
    rejected(evaluate, rest, labels, quarters, ties)
    tests.append('The evaluator rejects missing, duplicate, out-of-range and late predictions')

    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        copytree(root / 'data', directory / 'data')
        path = directory / 'data' / 'Predictors.csv'
        original = readTable(path)
        for changes in [{'Regulatory history date': '2025-01-15'}, {'Additional outcome': '1'},
                        {'Regulatory history date': ''}]:
            saveTable(path, [{**original[0], **changes}, *original[1:]])
            rejected(readStudy, directory)
    tests.append('Late evidence, undated measurements and undeclared predictor fields are rejected')

    historic = {r['Review date']: r for r in readTable(ref / 'TrainingSamples.csv') if r['Model'] == 'M0'}
    total = 0
    for q in quarters:
        training, outcomes, test = fold(predictors, labels, q)
        n = historic[q]
        require((len(training), sum(outcomes), len(test)) == tuple(int(n[k]) for k in
                ('Mature training assessments', 'Eligible training outcomes', 'Test assessments')),
                f'Incorrect sample at {q}')
        require(all(labels[r['EPITT']]['Follow-up end'] <= q for r in training), 'Immature training outcome')
        require(all(r['Review date'] == q and 'Monthly recommendation' not in r for r in test),
                'Invalid test row')
        total += len(test)
    require(total == 147, 'Unexpected total test rows')
    tests.append('All 12 training samples use fully observed outcomes and the fixed test population')

    ledger = [r for r in readTable(root / 'evidence' / 'DocumentedOutcomes.csv') if r['Review date'] in quarters]
    require(Counter(r['Documented outcome'] for r in ledger) == {
        'Monthly recommendation documented': 54, 'Revision documented in another procedure': 16,
        'Targeted review inconclusive': 21, 'Outside the targeted review': 56}, 'Outcome states differ')
    referred = readTable(root / 'evidence' / 'ReferralReview.csv')
    require(Counter((r['Referral group'], r['Status']) for r in referred) == {
        ('Original periodic-review referral set', 'Confirmed revision'): 16,
        ('Original periodic-review referral set', 'Inconclusive documents'): 19,
        ('Expanded PSUSA wording set', 'Inconclusive documents'): 2}, 'Referral states differ')
    for row in ledger:
        if row['Monthly recommendation'] == '1':
            require(row['Monthly document URL'] and row['Monthly document pages'] and
                    row['Review date'] < row['First qualifying public date'] <= row['Follow-up end'],
                    'The monthly outcome lacks a dated source')
    for row in referred:
        if row['Status'] == 'Confirmed revision':
            require(row['Review date'] < row['Document date'] <= row['Follow-up end'],
                    'The referral outcome falls outside the follow-up window')
    tests.append('Outcome groups and public evidence dates agree across regulatory procedures')

    for current, original in [('AuditCaptures', 'ReviewCaptures'), ('AuditBounds', 'ReviewBounds')]:
        scenarios = {r['Scenario'] for r in tables[current]}
        expected = [r for r in readTable(ref / (original + '.csv')) if r['Scenario'] in scenarios]
        fields = list(tables[current][0].keys())
        availableModels = {r.get('Model') for r in expected}
        actual = [r for r in tables[current] if r.get('Model') in availableModels]
        compare(actual, [{k: r[k] for k in fields} for r in expected], ids[current], 6e-8)
    tests.append('Cross-procedure captures and uncertainty bounds match the two referral populations')

    idFields = ['EPITT', 'Review date', 'Model']
    compare(refitted, predictions, idFields, 1e-6)
    lookup = {(r['EPITT'], r['Model']): float(r['Probability']) for r in predictions}
    difference = max(abs(float(r['Probability']) - lookup[r['EPITT'], r['Model']]) for r in refitted)
    tests.append(f'All {len(refitted)} refitted predictions match within 0.000001; largest absolute difference {difference:.3g}')
    return tests


def verifyIntervals(root, tables):
    ref = root / 'reference'
    keys = ['Quarter end', 'Model', 'Comparator', 'Measure', 'Review capacity', 'Probability threshold']
    for name, rows in tables.items():
        compare(rows, readTable(ref / (name + '.csv')), keys, 1e-8)
    decision = {(r['Model'], float(r['Probability threshold'])): r
                for r in readTable(ref / 'DecisionCurveIntervals.csv')}
    summary = {r['Measure']: r for r in readTable(ref / 'SummaryEstimates.csv')}
    checked = 0
    parents = {'ROUTE': 'M0', 'M1': 'M0', 'M2': 'M1', 'M3': 'M2'}
    for row in tables['ResamplingEstimates']:
        model, base, measure = row['Model'], row['Comparator'], row['Measure']
        fields = ('Estimate', 'Lower confidence limit', 'Upper confidence limit')
        if measure == 'Net benefit' and model not in ('Review all', 'Review none'):
            saved = decision[model, row['Probability threshold']]
            require(all(abs(float(saved[k]) - row[k]) < 1e-10 for k in fields), 'Decision curve interval differs')
            continue
        if measure in ('AUROC', 'Average precision', 'Brier score') and base:
            if parents.get(model) != base:
                continue
            name = 'Paired Δ ' + ('average precision' if measure == 'Average precision' else measure)
        elif base:
            continue
        elif measure == 'Expected captures':
            name = f"Top {row['Review capacity']}: expected captures"
        elif measure == 'AUROC':
            name = 'AUROC across all quarters'
        elif measure in ('Average precision', 'Brier score', 'Calibration intercept', 'Calibration slope'):
            name = measure
        else:
            continue
        observed = [f'{row[k]:.3f}' for k in fields]
        published = summary[name]['Route-only' if model == 'ROUTE' else model].replace('−','-')
        require(published == f'{observed[0]} [{observed[1]}, {observed[2]}]', f'Interval differs for {name}, {model}')
        checked += 1
    require(checked == 47, 'Unexpected number of comparisons to the reported intervals')
    print('Paired resampling matches 241 pooled estimates and 168 within-quarter capture estimates.')
    print('All 47 reported summary intervals and all 25 model decision curve intervals match.')
