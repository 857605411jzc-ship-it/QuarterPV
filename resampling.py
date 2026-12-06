"""Percentile intervals for fixed predictions using paired samples of quarters and assessments."""
from collections import defaultdict
import numpy as np
from scipy.special import expit, logit
from methods import models, capacities, cutoffs


comparisons = [('ROUTE', 'M0'), ('M1', 'M0'), ('M2', 'M1'), ('M3', 'M2'),
               ('M1', 'ROUTE'), ('M2', 'ROUTE'), ('M3', 'ROUTE')]
statNames = ['AUROC', 'Average precision', 'Brier score', 'Calibration intercept', 'Calibration slope']
repetitions = 2000
seed = 84017


def calibration(outcome, probability):
    values = logit(np.clip(probability, 1e-12, 1 - 1e-12))
    scale = values.std()
    cases, controls = values[outcome == 1], values[outcome == 0]
    if (scale < 1e-10 or not len(cases) or not len(controls) or
            cases.min() >= controls.max() or controls.min() >= cases.max()):
        return np.nan, np.nan
    mean = values.mean()
    x = (values - mean) / scale
    intercept = float(logit(outcome.mean()))
    slope = 0.
    for step in range(60):
        fitted = expit(intercept + slope * x)
        residual = outcome - fitted
        weight = fitted * (1 - fitted)
        aa, ab, bb = weight.sum(), weight @ x, weight @ (x * x)
        determinant = aa * bb - ab * ab
        if determinant <= 1e-14:
            break
        sa, sb = residual.sum(), residual @ x
        da = (bb * sa - ab * sb) / determinant
        db = (aa * sb - ab * sa) / determinant
        stepSize = min(1., 3 / max(3., abs(da), abs(db)))
        intercept += stepSize * da
        slope += stepSize * db
        if max(abs(da), abs(db)) < 1e-7:
            return intercept - slope * mean / scale, slope / scale
    return np.nan, np.nan


def performance(outcome, probability):
    brier = np.mean((probability - outcome) ** 2)
    if outcome.min() == outcome.max():
        return np.nan, np.nan, brier, np.nan, np.nan
    order = np.argsort(-probability, kind='stable')
    sizes = np.append(np.where(np.diff(probability[order]) != 0)[0] + 1, len(order))
    hits = np.cumsum(outcome[order])[sizes - 1]
    missed = sizes - hits
    cases = np.diff(hits, prepend=0)
    controls = np.diff(missed, prepend=0)
    auc = np.sum(cases * (missed[-1] - missed + .5 * controls)) / (hits[-1] * missed[-1])
    average = np.sum(cases * (hits / sizes)) / hits[-1]
    return auc, average, brier, *calibration(outcome, probability)


def quarterCaptures(outcome, probability):
    """Compute expected captures within each sampled quarter, sharing boundary slots uniformly."""
    n = probability.shape[1]
    totals = []
    for k in capacities:
        slots = min(k, n)
        boundary = np.partition(probability, n - slots, axis=1)[:, n - slots:n - slots + 1, :]
        above = probability > boundary
        at = probability == boundary
        chance = (slots - above.sum(axis=1)) / at.sum(axis=1)
        totals.append((above * outcome[:, :, None]).sum(axis=1) +
                      (at * outcome[:, :, None]).sum(axis=1) * chance)
    return np.stack(totals, axis=1)


def entry(model, comparator, measure, capacity, threshold, values, quarter=''):
    valid = values[1:][np.isfinite(values[1:])]
    lower, upper = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
    return {'Quarter end': quarter, 'Model': model, 'Comparator': comparator, 'Measure': measure,
            'Review capacity': capacity, 'Probability threshold': threshold, 'Estimate': values[0],
            'Lower confidence limit': lower, 'Upper confidence limit': upper, 'Valid resamples': len(valid)}


def intervals(predictions, labels, quarters):
    byModel = {(r['EPITT'], r['Model']): float(r['Probability']) for r in predictions}
    signals = sorted({i for i, m in byModel}, key=lambda i: (labels[i]['Review date'], int(i)))
    outcomes = np.array([float(labels[i]['Monthly recommendation']) for i in signals])
    forecasts = np.array([[byModel[i, m] for m in models] for i in signals])
    groups = [np.array([j for j, i in enumerate(signals) if labels[i]['Review date'] == q]) for q in quarters]
    selections = [list(groups)]
    byQuarter = defaultdict(list)
    rng = np.random.default_rng(seed)
    for j, group in enumerate(groups):
        byQuarter[j].append((0, group))
    for draw in range(1, repetitions + 1):
        sampled = []
        for j in rng.integers(len(groups), size=len(groups)):
            group = rng.choice(groups[j], size=len(groups[j]), replace=True)
            sampled.append(group)
            byQuarter[j].append((draw, group))
        selections.append(sampled)

    nDraws = repetitions + 1
    nModels = len(models)
    totals = np.zeros((nDraws, len(capacities), nModels))
    slots = np.zeros((nDraws, len(capacities)))
    perQuarter = []
    for j, original in enumerate(groups):
        positions, indices = zip(*byQuarter[j])
        indices = np.array(indices)
        np.add.at(totals, np.array(positions), quarterCaptures(outcomes[indices], forecasts[indices]))
        np.add.at(slots, np.array(positions), [min(k, len(original)) for k in capacities])
        generator = np.random.default_rng(seed + j)
        indices = np.vstack([original, original[generator.integers(len(original), size=(repetitions, len(original)))]])
        conditional = quarterCaptures(outcomes[indices], forecasts[indices])
        conditionalModels = [(m, '') for m in ('M0', 'M1', 'M2', 'M3')]
        conditionalPairs = [('M1', 'M0'), ('M2', 'M1'), ('M3', 'M2')]
        for a, b in conditionalModels + conditionalPairs:
            for h, k in enumerate(capacities):
                vector = conditional[:, h, models.index(a)]
                if b:
                    vector = vector - conditional[:, h, models.index(b)]
                perQuarter.append(entry(a, b, 'Expected captures', k, '', vector, quarters[j]))

    estimates = np.zeros((nDraws, nModels, len(statNames)))
    curves = np.zeros((nDraws, nModels, len(cutoffs)))
    thresholds = np.array(cutoffs)
    events = np.empty(nDraws)
    sizes = np.empty(nDraws)
    for draw, sampled in enumerate(selections):
        index = np.concatenate(sampled)
        y, p = outcomes[index], forecasts[index]
        sizes[draw] = len(index)
        events[draw] = y.sum()
        for j in range(nModels):
            estimates[draw, j] = performance(y, p[:, j])
        chosen = p[:, :, None] >= thresholds
        positive = (chosen * y[:, None, None]).sum(axis=0)
        negative = (chosen * (1 - y[:, None, None])).sum(axis=0)
        curves[draw] = (positive - negative * thresholds / (1 - thresholds)) / len(y)

    pooled = []
    for a, b in [(m, '') for m in models] + comparisons:
        modelIndex = models.index(a)
        metrics = estimates[:, modelIndex, :]
        if b:
            metrics = metrics - estimates[:, models.index(b), :]
        for j, name in enumerate(statNames):
            pooled.append(entry(a, b, name, '', '', metrics[:, j]))
        if not b:
            for j, t in enumerate(cutoffs):
                pooled.append(entry(a, '', 'Net benefit', '', t, curves[:, modelIndex, j]))
        for h, k in enumerate(capacities):
            captured = totals[:, h, modelIndex]
            available = slots[:, h]
            if b:
                captured = captured - totals[:, h, models.index(b)]
            with np.errstate(divide='ignore', invalid='ignore'):
                rows = [('Expected captures', '', captured), ('Precision at capacity', '', captured / available),
                        ('Recall at capacity', '', captured / events)]
            if not b:
                rows.append(('Slots', '', available))
            for t in ((.30,) if b else cutoffs):
                falsePositive = -captured if b else available - captured
                rows.append(('Net benefit at capacity', t, (captured - falsePositive * t / (1 - t)) / sizes))
            for name, t, vector in rows:
                pooled.append(entry(a, b, name, k, t, vector))
    for t in cutoffs:
        pooled.append(entry('Review all', '', 'Net benefit', '', t, (events - (sizes - events) * t / (1 - t)) / sizes))
        pooled.append(entry('Review none', '', 'Net benefit', '', t, np.zeros(nDraws)))
    return {'ResamplingEstimates': pooled, 'QuarterCaptureIntervals': perQuarter}
