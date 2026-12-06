"""Draw quarterly forecast, calibration, source coverage and follow-up capacity figures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from Style import readTable, output, BLACK, BLUE, GREEN, RED, GRAY as LIGHT, applyStyle, export
GRAY, GRID = (BLACK, LIGHT)
SERIES = ('M0', 'M1', 'M2', 'M3')
FULL = 'All held-out assessments'
ROUTED = 'All initial procedures'
RETRAIN = 'Refit within one procedure'
plt.rcParams.update({'axes.titlesize': 10.2, 'axes.labelsize': 9, 'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5, 'legend.fontsize': 8, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.handlelength': 1.7, 'legend.handletextpad': 0.45, 'axes.axisbelow': True})
applyStyle()

def pick(table, **criteria):
    selected = np.ones(len(table), dtype=bool)
    for k, v in criteria.items():
        selected &= table[k].eq(v)
    rows = table.loc[selected]
    if len(rows) != 1:
        raise ValueError(f'Expected one {criteria}, got {len(rows)}')
    return rows.iloc[0]

def panel(ax, letter, title):
    ax.set_title(title, loc='left', pad=10, weight='bold', x=0.0)
    ax.text(-0.145, 1.083, letter, transform=ax.transAxes, weight='bold', fontsize=13, va='center')

def point(ax, row, ypos, color, marker='o'):
    v, lo, hi = row[['estimate', 'lower95', 'upper95']].to_numpy(float)
    ax.errorbar(v, ypos, xerr=np.array([[v - lo], [hi - v]]), marker=marker, ms=4.9, color=color,
        elinewidth=1.1, capsize=2, capthick=0.85, lw=0, markeredgewidth=0.7, zorder=3)

def key(ax, labels, markers, colors, **kwargs):
    handles = [Line2D([], [], color=c, linestyle='none', marker=m, markersize=5) for m, c in zip(markers, colors)]
    return ax.legend(handles, labels, **kwargs)

def rankedAxis(ax, labels, pos):
    ax.set_yticks(pos, labels)
    ax.set_ylim(min(pos) - 0.55, max(pos) + 0.57)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color=GRID, linewidth=0.55)

def write(fig, dest, name):
    export(fig, dest, name[-1])

def temporal(d, out):
    pred = d['Quarterly predictions']
    metrics = d['Forecast performance']
    increments = d['Paired model differences']
    fig = plt.figure(figsize=(7.75, 7.02))
    gs = fig.add_gridspec(2, 2, left=0.089, right=0.977, top=0.94, bottom=0.328, wspace=0.41, hspace=0.79)
    a = fig.add_subplot(gs[0, 0])
    panel(a, 'A', 'New signals by test quarter')
    frame = pred.groupby('landmark').y.agg(['size', 'sum'])
    dates = pd.PeriodIndex(pd.to_datetime(frame.index), freq='Q')
    positions = np.arange(len(frame))
    a.bar(positions, frame['size'], width=0.75, facecolor='white', edgecolor=BLUE, linewidth=0.8)
    a.bar(positions, frame['sum'], width=0.75, color=GREEN)
    for i in range(2):
        a.axvline(3.5 + 4 * i, color=GRID, lw=0.55)
    a.set_xticks(positions, ['Q' + str(q.quarter) for q in dates], fontsize=7.1)
    for yr in dates.year.unique():
        a.text(np.mean(positions[dates.year == yr]), -0.2, str(yr), ha='center', va='top',
            transform=a.get_xaxis_transform())
    a.set_ylabel('Signals')
    a.set_ylim(0, 22)
    a.set_yticks([0, 5, 10, 15, 20])
    a.set_xlim(-0.6, len(frame) - 0.4)
    a.legend(handles=[Patch(facecolor=GREEN, label='Section 1 action'),
        Patch(facecolor='white', edgecolor=BLUE, label='No Section 1 action')], loc='upper left', ncol=2,
        bbox_to_anchor=(-0.02, 1.015), borderaxespad=0, columnspacing=0.7, handlelength=1.05, fontsize=7.6)
    b = fig.add_subplot(gs[0, 1])
    panel(b, 'B', 'Discrimination across test quarters')
    ypos = np.arange(3, -1, -1)
    rankedAxis(b, SERIES, ypos)
    for m, y in zip(SERIES, ypos):
        for met, dy, color, shape in (('auroc', 0.13, BLUE, 'o'), ('Average precision', -0.13, GREEN, 's')):
            point(b, pick(metrics, frame=FULL, metric=met, model=m), y + dy, color, shape)
    b.set_xlim(0.15, 0.84)
    b.set_xticks([0.2, 0.4, 0.6, 0.8])
    b.set_xlabel('Estimate and 95% confidence interval')
    key(b, ['AUROC', 'Average precision'], ['o', 's'], [BLUE, GREEN], loc='lower right',
        bbox_to_anchor=(1.0, -0.42), ncol=2, columnspacing=0.7, borderaxespad=0, fontsize=7.6)
    c = fig.add_subplot(gs[1, 0])
    panel(c, 'C', 'Calibration of four-quarter predictions')
    c.plot([0, 1], [0, 1], linestyle='--', color=GRID, lw=0.85)
    for model, co, style, shape in (('M2', GREEN, '-', 'o'), ('M3', RED, ':', 's')):
        lo, hi = pred['p' + model].quantile([0.05, 0.95])
        x = np.linspace(lo, hi, 200)
        a0 = pick(metrics, frame=FULL, model=model, metric='calibration intercept').estimate
        slope = pick(metrics, frame=FULL, model=model, metric='calibration slope').estimate
        y = 1 / (1 + np.exp(-(a0 + slope * np.log(x / (1 - x)))))
        c.plot(x, y, color=co, linestyle=style, lw=1.35)
        q = pd.qcut(pred['p' + model], 4, duplicates='drop')
        g = pred.groupby(q, observed=True)
        c.scatter(g['p' + model].mean(), g['y'].mean(), s=21, marker=shape, color=co, edgecolor='white',
            lw=0.4, zorder=3)
    c.set(xlim=(0, 1), ylim=(0, 1), xlabel='Predicted probability', ylabel='Observed action proportion')
    c.set_xticks([0, 0.25, 0.5, 0.75, 1])
    c.set_yticks([0, 0.25, 0.5, 0.75, 1])
    c.grid(color=GRID, lw=0.45)
    c.legend(handles=[Line2D([], [], marker='o', markersize=4, color=GREEN, label='M2'),
        Line2D([], [], marker='s', markersize=4, color=RED, ls=':', label='M3'),
        Line2D([], [], color=GRID, ls='--', label='Ideal')], ncol=3, loc='upper left', borderaxespad=0.15,
        fontsize=7.5, columnspacing=0.7)
    dAx = fig.add_subplot(gs[1, 1])
    panel(dAx, 'D', 'Incremental discrimination and error')
    dAx.axis('off')
    spaces = gs[1, 1].subgridspec(1, 2, wspace=0.29)
    deltaPairs = list(zip(SERIES[1:], SERIES[:-1]))
    names = ['M1 − M0', 'M2 − M1', 'M3 − M2']
    for j, (metric, lower, upper, ticks,
        caption) in enumerate((('auroc', -0.11, 0.5, [0, 0.2, 0.4], 'Δ AUROC'),
        ('brier', -0.08, 0.08, [-0.05, 0, 0.05], 'Δ Brier'))):
        ax = fig.add_subplot(spaces[0, j])
        pp = [2, 1, 0]
        rankedAxis(ax, names if j == 0 else [''] * 3, pp)
        for (child, parent), y in zip(deltaPairs, pp):
            point(ax, pick(increments, frame=FULL, model=child, reference=parent, metric=metric), y,
                BLUE if j == 0 else RED)
        ax.axvline(0, color=GRID, lw=0.75, ls='--', zorder=1)
        ax.set_xlim(lower, upper)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.2g'))
        ax.set_xlabel(caption)
        ax.tick_params(axis='y', labelsize=7.5)
    coverage = d['Feature coverage'].query("sample=='Held-out assessments'").set_index('block')
    labels = [('reg', 'Regulatory record'), ('age', 'Drug age'), ('faers', 'FAERS'), ('atc', 'ATC drug class'),
        ('chem', 'Chemical similarity'), ('target', 'ChEMBL targets')]
    e = fig.add_axes([0.089, 0.045, 0.888, 0.134])
    e.set_xlim(0, 3)
    e.set_ylim(0, 2.15)
    e.axis('off')
    e.text(-0.052, 1.15, 'E', transform=e.transAxes, fontsize=13, weight='bold', va='center')
    e.text(0, 1.15, 'Signals with directly measured predictors', transform=e.transAxes, fontsize=10.2,
        weight='bold', va='center')
    for i, (block, label) in enumerate(labels):
        row = coverage.loc[block]
        n, nall = (int(row.measured), int(row.n))
        x = i % 3 + 0.005
        y = 1.56 if i < 3 else 0.55
        width = 0.72
        co = GREEN if block == 'target' else BLUE
        e.text(x, y + 0.12, label, fontsize=8, va='bottom')
        e.text(x + width, y + 0.12, f'{n}/{nall}', fontsize=8.2, weight='bold', va='bottom', ha='right', color=co)
        e.barh(y - 0.1, width, height=0.105, left=x, color=LIGHT)
        e.barh(y - 0.1, width * n / nall, height=0.105, left=x, color=co)
    write(fig, out, 'Figure3')

def routing(d, out):
    pred = d['Quarterly predictions']
    full = d['Procedure performance']
    fig = plt.figure(figsize=(7.75, 8.1))
    gs = fig.add_gridspec(2, 2, left=0.089, right=0.977, top=0.947, bottom=0.414, wspace=0.41, hspace=0.93)
    a = fig.add_subplot(gs[0, 0])
    panel(a, 'A', 'Recommendations by initial procedure')
    a.axis('off')
    psur = pred.regPsur.eq(1)
    req = pred.regExplicitRequest.eq(1) & ~psur
    other = ~req & ~psur
    witnesses = d['Verified reports']
    matched = set(witnesses.epitt)
    psurIds = set(pred.loc[psur, 'epitt'])
    if not matched.issubset(psurIds) or not witnesses.epitt.is_unique:
        raise ValueError('Unexpected PSUSA overlap')
    review = d['Referral review']
    if len(review) != 35 or set(review.epitt) != psurIds or (not review.epitt.is_unique):
        raise ValueError('PSUR audit must account for the entire frozen referral set')
    confirmed = set(review.loc[review.status.eq('Confirmed revision'), 'epitt'])
    if not matched.issubset(confirmed):
        raise ValueError('Earlier verified source links are missing')
    byChannel = review.loc[review.status.eq('Confirmed revision'), 'channel'].value_counts().to_dict()
    if byChannel != {'Direct PSUSA assessment': 15, 'Parallel Type II variation': 1}:
        raise ValueError('Unexpected counts by procedure')
    cols = [0.001, 0.555, 0.745, 0.945]
    for x, label, ha in zip(cols, ['Entry route', 'Signals', 'Monthly\nSection 1', 'Additional\nrevisions'],
        ['left', 'center', 'center', 'center']):
        a.text(x, 0.84, label, transform=a.transAxes, ha=ha, va='center', fontsize=8.0, weight='bold')
    a.plot([0, 1], [0.72, 0.72], color=BLUE, lw=0.75, transform=a.transAxes)
    for i, (group, mask, external) in enumerate((('Explicit request¹', req, '—'),
        ('PSUR-coded referral', psur, '≥' + str(len(confirmed))), ('Other coding²', other, '—'))):
        y = 0.59 - i * 0.19
        for x, s, ha in zip(cols, [group, str(mask.sum()), str(pred.loc[mask, 'y'].sum()), external],
            ['left', 'center', 'center', 'center']):
            positive = s.startswith('≥')
            a.text(x, y, s, transform=a.transAxes, ha=ha, va='center', fontsize=9.3,
                color=RED if positive else BLUE, weight='bold' if positive else 'normal')
    a.plot([0, 1], [0.1, 0.1], color=BLUE, lw=0.75, transform=a.transAxes)
    a.text(0, -0.015, '¹ Further-data request without a PSUR code.', transform=a.transAxes, fontsize=7.15,
        va='top')
    a.text(0, -0.125, '² Two other entries explicitly named a PSUSA.', transform=a.transAxes, fontsize=7.15,
        va='top')
    a.text(0, -0.235, 'PSUR, periodic safety update report.', transform=a.transAxes, fontsize=7.4, va='top')
    a.text(0, -0.345, 'PSUSA, periodic safety update report single assessment.', transform=a.transAxes,
        fontsize=7.4, va='top')
    bestRank = {model: pred.groupby('landmark')['p' + model].rank(ascending=False,
        method='min') for model in ('M1', 'M2', 'M3')}
    if any(((ranks[pred.epitt.isin(confirmed)] <= 5).any() for ranks in bestRank.values())):
        raise ValueError('Unexpected additional action in the first five ranks')
    b = fig.add_subplot(gs[0, 1])
    panel(b, 'B', 'Discrimination within one procedure')
    models = ('M1', 'M2', 'M3')
    ypos = [2, 1, 0]
    rankedAxis(b, models, ypos)
    for model, y in zip(models, ypos):
        for scope, dy, co, mk in ((ROUTED, 0.14, BLUE, 'o'), (RETRAIN, -0.14, RED, 's')):
            point(b, pick(full, frame=scope, model=model, metric='auroc'), y + dy, co, mk)
    b.set_xlim(0.28, 0.84)
    b.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    b.axvline(0.5, lw=0.7, color=GRID, ls='--')
    fullM2 = pick(full, frame=ROUTED, model='M2', metric='auroc').estimate
    sameM2 = pick(full, frame=RETRAIN, model='M2', metric='auroc').estimate
    b.set_xlabel('AUROC and 95% confidence interval')
    key(b, ['All routes (147)', 'Single-route refit (110)'], ['o', 's'], [BLUE, RED], loc='upper center',
        bbox_to_anchor=(0.5, -0.29), borderaxespad=0.0, fontsize=7.75, ncol=2, columnspacing=0.55,
        handlelength=0.85)
    b.text(0.5, -0.48, f'M2 AUROC fell from {fullM2:.3f} to {sameM2:.3f}', transform=b.transAxes, fontsize=8.1,
        ha='center', color=BLUE)
    c = fig.add_subplot(gs[1, 0])
    panel(c, 'C', 'Captures at fixed quarterly capacity')
    order = ['M0', 'M1', 'M2', 'M3', 'ROUTE']
    yy = np.arange(4, -1, -1)
    rankedAxis(c, ['M0', 'M1', 'M2', 'M3', 'Route only'], yy)
    for model, y in zip(order, yy):
        values = [pick(d['Procedure captures'], frame=ROUTED, model=model, k=k,
            metric='captured expected').estimate for k in (3, 5)]
        c.plot(values, [y, y], lw=1.05, color=GRID)
        for x, co, mk, dx, ha in ((values[0], BLUE, 'o', -0.43, 'right'), (values[1], GREEN, 's', 0.43, 'left')):
            c.scatter(x, y, s=23, c=co, marker=mk, zorder=3)
            c.text(x + dx, y, f'{x:.1f}', ha=ha, va='center', fontsize=8, color=co)
    c.set_xlim(10, 32)
    c.set_xticks([10, 15, 20, 25, 30])
    c.set_xlabel('Expected actions captured over 12 quarters')
    key(c, ['Top 3 (36 slots)', 'Top 5 (60 slots)'], ['o', 's'], [BLUE, GREEN], loc='upper center',
        bbox_to_anchor=(0.53, -0.29), ncol=2, borderaxespad=0.0, fontsize=7.7, columnspacing=0.8)
    e = fig.add_subplot(gs[1, 1])
    panel(e, 'D', 'Net benefit of regulatory follow-up')
    specs = [('ROUTE', 'Route only', BLUE, '-', 'o'), ('M2', 'M2', GREEN, '-', '^'),
        ('M3', 'M3', RED, ':', 's'), ('Follow all', 'Follow all', GRAY, '--', None),
        ('Follow none', 'Follow none', BLACK, '-.', None)]
    for model, label, co, ls, marker in specs:
        seq = d['Procedure decision curves'].query("frame==@ROUTED and model==@model and metric=='net benefit'").sort_values('threshold')
        if len(seq) != 5:
            raise ValueError('Expected five predeclared thresholds')
        e.plot(seq.threshold, seq.estimate, label=label, color=co, ls=ls, marker=marker, ms=4, lw=1.15)
    e.set_xlim(0.09, 0.51)
    e.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    e.xaxis.set_major_formatter(ticker.PercentFormatter(1, 0))
    e.set_ylim(-0.3, 0.36)
    e.set_yticks([-0.2, 0, 0.2])
    e.set_xlabel('Assumed probability threshold')
    e.set_ylabel('Net benefit')
    e.grid(axis='y', color=GRID, lw=0.55)
    e.legend(loc='lower left', bbox_to_anchor=(0.0, 0.01), ncol=2, columnspacing=0.7, fontsize=7.3,
        handlelength=1.8, borderaxespad=0.1)
    fullList = review.loc[review.status.eq('Confirmed revision')].sort_values('epitt').reset_index(drop=True)
    half = (len(fullList) + 1) // 2
    if half > 12 or half < 3:
        raise ValueError('Unexpected number of confirmed revisions')
    fig.text(0.043, 0.308, 'E', weight='bold', fontsize=13, va='center')
    fig.text(0.089, 0.308, 'Quarterly ranks for all confirmed additional revisions', weight='bold',
        fontsize=10.2, va='center')
    style = [('M1', 0.17, BLUE, 'o'), ('M2', 0.0, GREEN, '^'), ('M3', -0.17, RED, 's')]
    for col, block in enumerate((fullList.iloc[:half], fullList.iloc[half:])):
        lx = 0.088 + col * 0.47
        labs = fig.add_axes([lx, 0.072, 0.23, 0.177])
        labs.set_ylim(-0.55, half - 0.45)
        labs.set_axis_off()
        labs.text(0, 1.085, 'EPITT and drug', transform=labs.transAxes, fontsize=8, weight='bold')
        g = fig.add_axes([lx + 0.228, 0.072, 0.186, 0.177])
        g.set_ylim(-0.55, half - 0.45)
        g.set_xlim(0.6, 20)
        g.set_xticks([1, 5, 10, 15, 20])
        g.tick_params(axis='x', labelsize=7)
        g.set_yticks([])
        g.spines['left'].set_visible(False)
        g.grid(axis='x', color=GRID, lw=0.5)
        g.axvspan(0.6, 5.5, facecolor='white', edgecolor=GREEN, hatch='////', linewidth=0.0, zorder=0)
        g.axvline(5.5, lw=0.55, color=GREEN)
        for j, (_, row) in enumerate(block.iterrows()):
            y = half - 1 - j
            name = str(row.drug).split(' (')[0].replace('; ', ' + ')
            labs.text(0, y, str(row.epitt), fontsize=7.05, va='center', color=GRAY)
            labs.text(0.25, y, name, fontsize=7.05, va='center', color=BLUE)
            for model, shift, co, marker in style:
                ix = pred.index[pred.epitt.eq(row.epitt)].item()
                g.scatter(bestRank[model].loc[ix], y + shift, marker=marker, s=15, color=co, zorder=4)
        if col == 0:
            g.text(0.5, 1.08, 'Rank within quarter', transform=g.transAxes, ha='center', fontsize=8, weight='bold')
        else:
            key(g, ['M1', 'M2', 'M3'], ['o', '^', 's'], [BLUE, GREEN, RED], loc='lower right',
                bbox_to_anchor=(1.06, 1.045), ncol=3, borderaxespad=0, fontsize=7, handlelength=0.7,
                columnspacing=0.5)
    fig.text(0.089, 0.015,
        'Green hatching marks the first five places. Points show the most favourable rank for tied scores.',
        fontsize=7.4)
    write(fig, out, 'Figure4')
if __name__ == '__main__':
    tables = {name: readTable(name) for name in ['Quarterly predictions', 'Forecast performance',
        'Paired model differences', 'Procedure performance', 'Procedure captures',
        'Procedure decision curves', 'Feature coverage', 'Verified reports', 'Referral review']}
    temporal(tables, output)
    routing(tables, output)
