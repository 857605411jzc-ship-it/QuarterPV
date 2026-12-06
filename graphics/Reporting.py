"""Generate the first two figures from the archived quarterly study data."""
from datetime import date
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.dates as md
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from Style import readTable, parameter, output, BLACK, BLUE, GREEN, RED, GRAY as NEUTRAL, applyStyle, swatch, export
GRAY, MID, PALE, RULE, INK = (BLACK, NEUTRAL, NEUTRAL, NEUTRAL, BLACK)
applyStyle()

def panel(fig, letter, title, x, y):
    fig.text(x, y, letter, weight='bold', size=12.2, ha='left', va='center', color=INK)
    fig.text(x + 0.033, y, title, weight='bold', size=10.2, ha='left', va='center', color=INK)

def txt(fig, x, y, s, **kw):
    fig.text(x, y, s, ha=kw.pop('ha', 'left'), va=kw.pop('va', 'center'), size=kw.pop('size', 8.35), **kw)

def rule(fig, x1, x2, y):
    fig.add_artist(Line2D([x1, x2], [y, y], transform=fig.transFigure, color=RULE, lw=0.65))

def axis(fig, bounds):
    return fig.add_axes(bounds)

def clean(ax, orient='x'):
    ax.spines[['top', 'right', 'left' if orient == 'x' else 'bottom']].set_visible(False)
    ax.tick_params(length=0, pad=4, labelsize=8.1)
    ax.grid(axis=orient, lw=0.5, color=NEUTRAL, zorder=0)
    ax.set_axisbelow(True)

def dump(fig, folder, num):
    export(fig, folder, num)

def source1(out):
    packets = readTable('Reporting dates').set_index('sourceQuarter')
    data = readTable('Co-report origins')
    data = data.set_index(['period', 'group'])
    reg = parameter('Registry')
    q = reg['Matched title and description']
    fig = plt.figure(figsize=(7.65, 6.12))
    panel(fig, 'A', 'Report receipt, release and quarter-end prediction', 0.028, 0.967)
    clock = axis(fig, [0.186, 0.715, 0.748, 0.148])
    for i, s in enumerate(('2021Q4', '2022Q1', '2022Q2')):
        quarter = pd.Period(s, freq='Q')
        y = 2 - i
        start = quarter.start_time.date()
        end = quarter.end_time.date()
        public = date.fromisoformat(packets.loc[s, 'availableBy'])
        prediction = (quarter + 1).end_time.date()
        assert start <= end < public <= prediction
        l, r, v, d = md.date2num([start, end, public, prediction])
        clock.plot([l, r], [y, y], lw=4, color=BLUE, solid_capstyle='butt')
        clock.plot([r, d], [y, y], lw=0.8, color=MID)
        clock.plot(v, y, 'o', color=GREEN, ms=4.9)
        clock.plot(d, y, 'D', mfc='white', mec=RED, ms=4.2)
        clock.annotate(public.strftime('%d %b'), (v, y), xytext=(0, 4.4), textcoords='offset points',
            ha='center', va='bottom', size=8.1, color=GREEN)
    clock.set(ylim=(-0.45, 2.54), yticks=[2, 1, 0], yticklabels=['2021 Q4', '2022 Q1', '2022 Q2'],
        xlim=md.date2num([date(2021, 9, 15), date(2022, 10, 10)]))
    clock.xaxis.set_major_locator(md.MonthLocator(bymonth=[1, 4, 7, 10]))
    clock.xaxis.set_major_formatter(md.DateFormatter('%b %Y'))
    clean(clock)
    clock.legend(handles=[Line2D([0], [0], color=BLUE, lw=3.6, label='Receipt quarter'),
        Line2D([0], [0], marker='o', ms=4.7, mfc=GREEN, mec=GREEN, lw=0, label='Public release'),
        Line2D([0], [0], marker='D', ms=4.4, mfc='white', mec=RED, lw=0, label='Prediction date')], ncol=3,
        loc='center', bbox_to_anchor=(0.46, 1.32), frameon=False, handlelength=1.4, columnspacing=2.8,
        fontsize=8.3)
    rule(fig, 0.029, 0.962, 0.654)
    panel(fig, 'B', 'Origins of the next co-report', 0.028, 0.619)
    panel(fig, 'C', 'Co-reports supported only by old cases', 0.501, 0.619)
    periods = ['historical', 'development']
    years = ['2022 Q2–Q4', '2023 Q2–2024 Q3']
    labels = ['New CASEID', 'Known case, new pair', 'Prior case and pair only']
    cols = [BLUE, GREEN, RED]
    for i, c in enumerate(cols):
        xx = 0.065 if i in (0, 2) else 0.22
        yy = 0.571 if i < 2 else 0.542
        swatch(fig, xx, yy, c)
        txt(fig, xx + 0.015, yy, labels[i], color=INK, size=8.0)
    b = axis(fig, [0.065, 0.353, 0.383, 0.146])
    b.set_axis_off()
    b.set(xlim=(0, 100), ylim=(-0.46, 1.58))
    for i, (per, yr) in enumerate(zip(periods, years)):
        w = data.loc[per, 'All eligible pairs']
        n = int(w.hitPairQuarters)
        y = 1 - i
        cs = [int(w[c]) for c in ('anyCaseidNewToSlice', 'oldCaseNewPairWithoutNewCaseid', 'samePairUpdatesOnly')]
        assert sum(cs) == n
        b.text(0, y + 0.31, yr, ha='left', va='center', fontsize=8.5)
        b.text(100, y + 0.31, f'n = {n:,}', ha='right', va='center', color=GRAY, fontsize=8.2)
        cum = 0.0
        for k, (c, num) in enumerate(zip(cols, cs)):
            share = 100 * num / n
            b.barh(y, share, left=cum, height=0.18, color=c)
            if k == 0:
                b.text(cum + share / 2, y - 0.26, f'{share:.1f}%', color=BLACK, ha='center', va='center', size=8.1)
            cum += share
    c = axis(fig, [0.554, 0.352, 0.399, 0.145])
    clean(c)
    c.set(xlim=(0, 22.4), xticks=[0, 5, 10, 15, 20], yticks=[], ylim=(-0.27, 1.35))
    for i, per in enumerate(periods):
        y = 1 - i
        ends = []
        for j, (cc, marker, grp) in enumerate([(BLUE, 'o', 'All eligible pairs'),
            (RED, 's', 'Previously observed pairs')]):
            rec = data.loc[per, grp]
            pct = 100 * rec.samePairUpdatesOnly / rec.hitPairQuarters
            ends.append(pct)
            c.scatter(pct, y, s=20, color=cc, marker=marker, zorder=4)
            c.annotate(f'{pct:.2f}%', (pct, y), xytext=(0, 5.5), textcoords='offset points', ha='center',
                color=cc, size=8.1)
        c.plot(ends, [y, y], lw=0.8, color=MID, zorder=1)
        c.text(0.05, y, '2022' if i == 0 else '2023–24', size=8.1, ha='left', va='center', color=GRAY)
    c.legend(handles=[Line2D([0], [0], marker='o', ms=4, mfc=BLUE, mec=BLUE, lw=0, label='All eligible pairs'),
        Line2D([0], [0], marker='s', ms=4, mfc=RED, mec=RED, lw=0, label='Previously seen pairs')], ncol=1,
        loc='upper left', bbox_to_anchor=(-0.055, 1.6), frameon=False, labelspacing=0.14, handlelength=1.2,
        fontsize=8.1)
    c.set_xlabel('Percentage of next-quarter co-reports', fontsize=8.3, labelpad=3)
    rule(fig, 0.029, 0.962, 0.267)
    panel(fig, 'D', 'Serious adverse event counts across ClinicalTrials.gov versions', 0.028, 0.233)
    txt(fig, 0.064, 0.18, '32 trials with paired registry versions', weight='bold', size=8.6)
    txt(fig, 0.064, 0.138, 'Studies with positive cells in linked arms', size=8.25)
    txt(fig, 0.064, 0.093, 'Studies with all such cells unchanged', size=8.25)
    txt(fig, 0.439, 0.138, f"{q['Studies with positive cells in linked arms']}/{reg['selected']}", ha='right',
        color=BLUE, weight='bold', size=9)
    txt(fig, 0.439, 0.093,
        f"{q['Studies with unchanged matched cells']}/{q['Studies with positive cells in linked arms']}",
        ha='right', color=BLUE, weight='bold', size=9)
    txt(fig, 0.533, 0.18, 'Cells with unchanged event and risk counts', weight='bold', size=8.6)
    for j, (label, den, prefix, col) in enumerate([('Linked trial arms', q['Positive cells in linked arms'],
        '', GREEN), ('All positive cells', q['All positive cells'], '≥', BLUE)]):
        y = 0.133 - j * 0.06
        yes = q['unchanged']
        fraction = yes / den
        txt(fig, 0.533, y, label, size=8.3)
        txt(fig, 0.959, y, f'{prefix}{fraction:.2%}   ({yes:,}/{den:,})', ha='right', size=8.4, color=col)
        bar = axis(fig, [0.533, y - 0.024, 0.426, 0.008])
        bar.axis('off')
        bar.set(xlim=(0, 1), ylim=(0, 1))
        bar.barh(0.5, 1, height=1, color=PALE)
        bar.barh(0.5, fraction, height=1, color=col)
    dump(fig, out, 1)

def source2(out):
    ref = parameter('Published flags')
    qa = parameter('Paired flags')
    qc = parameter('Current entry flags')
    paired = readTable('First flag differences').dropna(subset=['publishedMgpsMinusChemQuarters',
        'projectedMgpsMinusChemQuarters'])
    cov = readTable('Ranking eligibility')
    budgets = readTable('Reporting and action yield')
    fig = plt.figure(figsize=(7.65, 7.05))
    panel(fig, 'A', 'First chemical flag relative to MGPS', 0.028, 0.969)
    panel(fig, 'B', 'Drug–event pairs eligible for ranking', 0.51, 0.969)
    leg = [('Earlier', GREEN), ('Same quarter', BLUE), ('Later', RED)]
    for xx, (s, col) in zip((0.06, 0.167, 0.316), leg):
        swatch(fig, xx, 0.925, col)
        txt(fig, xx + 0.015, 0.924, s, size=8.1)
    counts = [(ref['Chemical method earlier'], ref['Both methods in the same quarter'], ref['MGPS earlier'])]
    for field in ['publishedMgpsMinusChemQuarters', 'projectedMgpsMinusChemQuarters']:
        diff = paired[field]
        counts.append(((diff > 0).sum(), (diff == 0).sum(), (diff < 0).sum()))
    for j, (name, parts) in enumerate(zip(('Both methods flagged', 'Eligible for projection',
        'After applying eligibility'), counts)):
        y = 0.879 - 0.055 * j
        n = sum(parts)
        txt(fig, 0.061, y, name, size=8.0)
        txt(fig, 0.061, y - 0.019, f'n = {n:,}', size=7.8, color=GRAY)
        ax = axis(fig, [0.239, y - 0.019, 0.231, 0.032])
        ax.axis('off')
        ax.set(xlim=(0, n), ylim=(0, 1))
        cum = 0
        for count, col in zip(parts, (GREEN, BLUE, RED)):
            ax.barh(0.13, count, left=cum, height=0.24, color=col)
            if count / n > 0.2:
                ax.text(cum + count / 2, 0.74, f'{count / n:.0%}', ha='center', va='center', color=BLACK, size=8.0)
            cum += count
    b = axis(fig, [0.601, 0.759, 0.342, 0.12])
    clean(b, orient='y')
    ix = np.arange(3)
    for group, mode, sel, color, marker in [('Study-end entry', 'Quarterly reports', 'Study-end eligibility',
        RED, 'o'), ('Current entry + latest case', 'Distinct case', 'Contemporaneous eligibility', GREEN, 's')]:
        x = cov[cov['mode'].eq(mode) & cov.selection.eq(sel)].sort_values('quarter')
        b.plot(ix, x.nRankable, marker=marker, color=color, lw=1.1, ms=4.1, label=group, zorder=3)
        for i, n in enumerate(x.nRankable):
            b.annotate(f'{n:,}', (i, n), xytext=(0, 5 if color == RED else -6), textcoords='offset points',
                va='bottom' if color == RED else 'center', ha='center', color=color, fontsize=7.8)
    b.set(xlim=(-0.2, 2.2), ylim=(0, 2100), xticks=ix, xticklabels=['2022 Q1', 'Q2', 'Q3'],
        yticks=[0, 1000, 2000], yticklabels=['0', '1,000', '2,000'])
    b.legend(loc='center', bbox_to_anchor=(0.42, 1.32), frameon=False, ncol=1, fontsize=8.0, labelspacing=0.15,
        handlelength=1.5)
    rule(fig, 0.028, 0.963, 0.712)
    panel(fig, 'C', 'Recomputed first flags', 0.028, 0.68)
    panel(fig, 'D', 'Next-quarter case reporting', 0.51, 0.68)
    txt(fig, 0.061, 0.632, 'At three public prediction dates', size=8.1, color=GRAY)
    cases = [('Both rules', qc['Pairs flagged by both methods'], BLUE), ('Study-end only', qc['Study-end only'], RED),
        ('Current entry only', qc['Current entry only'], GREEN)]
    for j, (label, n, col) in enumerate(cases):
        y = 0.588 - 0.04 * j
        txt(fig, 0.061, y, label, size=8.3)
        b = axis(fig, [0.219, y - 0.01, 0.188, 0.021])
        b.set(xlim=(0, 625), ylim=(0, 1))
        b.axis('off')
        b.barh(0.5, n, height=0.7, color=col)
        txt(fig, 0.448, y, f'{n:,}', ha='right', color=col, weight='bold', size=8.4)
    dd = {int(k): int(v) for k, v in qa['Counts by difference in quarters'].items()}
    earlier = sum((v for k, v in dd.items() if k < 0))
    later = sum((v for k, v in dd.items() if k > 0))
    same = dd[0]
    txt(fig, 0.061, 0.46, f"Among the {qc['Pairs flagged by both methods']} in both lists, current entry was", size=8.0)
    txt(fig, 0.061, 0.434, f'later for {later}, simultaneous for {same}, earlier for {earlier}.', size=8.0)
    heat = readTable('Ranking methods')
    primary = heat.loc[heat.period.eq('2022Q1–Q3')].set_index(['method', 'k'])
    loose = budgets[budgets['mode'].eq('Quarterly reports') & budgets.selection.eq('Study-end eligibility')].set_index('k')
    ks = [20, 50, 100]
    methods = [('Chemical, study-end', 'study_end', RED), ('Chemical, current', 'chemical', GREEN),
        ('Report popularity', 'report popularity', BLUE), ('Historical pair count', 'pair frequency', GRAY)]
    ds = axis(fig, [0.546, 0.404, 0.404, 0.241])
    ds.set(xlim=(0, 1), ylim=(0, 1))
    ds.set_axis_off()
    coords = [0.55, 0.735, 0.92]
    for xcol, k in zip(coords, ks):
        ds.text(xcol, 0.94, f'Top {k}', ha='center', va='center', weight='bold', fontsize=8)
        ds.text(xcol, 0.817, f'{3 * k} slots', ha='center', va='center', color=GRAY, fontsize=7.3)
    ds.plot([0.0, 1], [0.735, 0.735], color=RULE, lw=0.65)
    for j, (name, method, col) in enumerate(methods):
        y = 0.635 - 0.162 * j
        ds.text(0, y, name, ha='left', va='center', fontsize=8.0, color=INK)
        for xcol, k in zip(coords, ks):
            if method == 'study_end':
                n = int(loose.loc[k, 'novelCaseidHits'])
            else:
                n = int(primary.loc[(method, k), 'newCaseidFixed'])
            ds.text(xcol, y, str(n), ha='center', va='center', fontsize=8.45, color=col)
            left = xcol - 0.062
            ds.plot([left, left + 0.124], [y - 0.068, y - 0.068], lw=1.75, color=PALE, solid_capstyle='butt')
            ds.plot([left, left + 0.124 * n / (3 * k)], [y - 0.068, y - 0.068], lw=1.75, color=col,
                solid_capstyle='butt')
    rule(fig, 0.028, 0.963, 0.388)
    panel(fig, 'E', 'Documented regulatory actions within four quarters', 0.028, 0.356)
    actionTotal = qa['Unique pairs with a documented action']
    assert actionTotal == 4
    totals = budgets[budgets['mode'].eq('Distinct case') & budgets.selection.eq('Contemporaneous eligibility')].set_index('k')
    for k, left, right in ((20, 0.061, 0.14), (50, 0.236, 0.315), (100, 0.412, 0.503)):
        hits = int(totals.loc[k, 'documentedAction4qHits'])
        assert hits == 0
        txt(fig, left, 0.315, f'Top {k}', color=GRAY, size=8.2)
        txt(fig, right, 0.315, f'{hits}/{actionTotal}', color=BLUE, size=9.2, weight='bold')
    actions = readTable('Actions at quarter end')
    actions = actions[actions.k.eq(100) & actions.quarter.eq('2022Q3')].sort_values(['source', 'drug'])
    assert len(actions) == 4 and actions.strictSliceRank.isna().all()
    txt(fig, 0.061, 0.264, 'Drug and event', size=8.4, weight='bold')
    txt(fig, 0.537, 0.264, 'Source', size=8.4, weight='bold')
    txt(fig, 0.631, 0.264, 'Current-entry status in 2022 Q3', size=8.4, weight='bold')
    rule(fig, 0.06, 0.966, 0.245)
    statusMap = {'Fewer than 25 chemical neighbours': 'Fewer than 25 chemical neighbours',
        'No matched exposed event': 'No matched exposed event',
        'Outside the eligible report count range': 'Fewer than 500 eligible reports'}
    for j, (_, r) in enumerate(actions.iterrows()):
        y = 0.215 - j * 0.044
        t = r.ptName.replace('Myelitis transverse', 'Transverse myelitis').lower()
        txt(fig, 0.061, y, r.drug.title() + ' and ' + t, size=8.25)
        txt(fig, 0.537, y, 'EMA' if r.source == 'EMA' else 'FDA', size=8.3, color=BLUE)
        txt(fig, 0.631, y, statusMap[r.strictCandidateStatus], size=8.15)
    dump(fig, out, 2)
if __name__ == '__main__':
    source1(output)
    source2(output)
