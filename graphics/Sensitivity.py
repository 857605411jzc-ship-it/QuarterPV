"""Draw the two supplementary figures from the published-protocol analysis tables."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter, MaxNLocator
import numpy as np
from Style import readTable, saveFigure
FONT = 'Times New Roman'
BLACK = '#000000'
BLUE = '#1F4E79'
RED = '#B2182B'
GREEN = '#1B7837'
GRAY = '#D9D9D9'
WHITE = '#FFFFFF'
mpl.rcParams.update({'font.family': FONT, 'font.size': 9, 'axes.labelsize': 9.4, 'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5, 'axes.edgecolor': BLACK, 'axes.labelcolor': BLACK, 'xtick.color': BLACK,
    'ytick.color': BLACK, 'text.color': BLACK, 'legend.labelcolor': BLACK, 'axes.linewidth': 0.65,
    'figure.facecolor': WHITE, 'axes.facecolor': WHITE, 'savefig.facecolor': WHITE, 'legend.frameon': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': True, 'axes.axisbelow': True})

def title(fig, x, y, letter, name):
    fig.text(x, y, letter, va='center', fontsize=13.0, weight='bold')
    fig.text(x + 0.034, y, name, va='center', fontsize=10.5, weight='bold')

def common(ax):
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.tick_params(axis='x', length=2.7, width=0.6, pad=3)
    ax.tick_params(axis='y', length=0, pad=5)
    ax.set_axisbelow(True)

def labels(ax, rows, ys):
    for row, y in zip(rows, ys):
        ax.text(0, y, row, transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=8.55,
            linespacing=1.05)
    ax.set_ylim(-0.56, len(rows) - 0.43)
    ax.set_axis_off()

def rowAxes(fig, x, bottom, h, labelw, width=0.448):
    text = fig.add_axes([x, bottom, labelw, h])
    ax = fig.add_axes([x + labelw, bottom, width - labelw, h])
    return (text, ax)

def bars(fig, x, bottom, h, labelw, names, amounts, annotations, colors):
    text, ax = rowAxes(fig, x, bottom, h, labelw)
    ys = np.arange(len(names))[::-1]
    labels(text, names, ys)
    ax.set_ylim(text.get_ylim())
    ax.barh(ys, amounts, height=0.39, color=colors, zorder=2)
    ax.set_xlim(0, 1.2)
    ax.spines['bottom'].set_bounds(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_yticks([])
    for y, value, annotation in zip(ys, amounts, annotations):
        ax.text(value + 0.022, y, annotation, va='center', ha='left', fontsize=8.6)
    common(ax)
    return ax

def forest(fig, x, bottom, h, labelw, names, rows, colors, markers, xlim, ticks):
    tx, ax = rowAxes(fig, x, bottom, h, labelw)
    ys = np.arange(len(names))[::-1]
    labels(tx, names, ys)
    ax.set_ylim(tx.get_ylim())
    ax.set_xlim(xlim)
    ax.axvline(0, ls=(0, (3, 3)), color=BLACK, lw=0.65, zorder=1)
    for y, (v, l, u), c, marker in zip(ys, rows, colors, markers):
        assert l <= v <= u and xlim[0] <= l and (u <= xlim[1])
        ax.errorbar(v, y, xerr=[[v - l], [u - v]], fmt=marker, color=c, lw=1.3, capsize=2.25, capthick=0.9,
            ms=4.4, zorder=4)
    ax.set_xticks(ticks)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,
        pos: '0' if abs(v) < 1e-11 else f'{v:.2f}'.replace('-', '−')))
    common(ax)
    return ax

def s1():
    c = readTable('Feature coverage').query("sample=='Held-out assessments'").set_index('block')
    assert c.n.eq(147).all()
    sub = readTable('Drug class estimates').query("scope=='Deployed models'").set_index('group')
    groups = ['Small molecule', 'biologic']
    srows = sub.loc[groups]
    v = c.loc[['reg', 'age', 'faers', 'atc', 'chem', 'target'], 'measured'].to_numpy()
    assert list(v) == [147, 97, 85, 96, 63, 46]
    assert srows.directM3.sum() == 46
    alternatives = ['Corrected dates', 'Original dates', 'Stable entry record', 'Alternative ingredient scope',
        'All forecastable quarters']
    sensit = []
    for co in alternatives:
        part = readTable('Cohort sensitivity').query('cohort==@co')
        assert len(part) == 1
        sensit.append(part[['estimate', 'lower95', 'upper95']].iloc[0].tolist())
    subgroup = sub.loc[groups + ['Small molecule minus biologic'],
        ['brierDeltaM3MinusM2', 'lower95', 'upper95']].to_numpy()
    assert abs(subgroup[0, 0] - subgroup[1, 0] - subgroup[2, 0]) < 1e-10
    fig = plt.figure(figsize=(7.6, 5.72))
    title(fig, 0.02, 0.952, 'A', 'Data available at entry')
    title(fig, 0.525, 0.952, 'B', 'Direct targets by drug class')
    a = bars(fig, 0.025, 0.62, 0.259, 0.133,
        ['Regulatory record', 'Drug age', 'FAERS', 'ATC', 'Chemical structure', 'ChEMBL target'], v / 147,
        [str(n) for n in v], [BLUE] * 5 + [GREEN])
    a.set_xlabel('Coverage among 147 assessments', labelpad=5)
    b = bars(fig, 0.53, 0.62, 0.259, 0.117, ['Small molecule', 'Biologic'],
        (srows.directM3 / srows.n).to_numpy(), [f'{int(r.directM3)}/{int(r.n)}' for _, r in srows.iterrows()],
        [BLUE, GREEN])
    b.set_xlabel('Direct target coverage', labelpad=5)
    title(fig, 0.02, 0.457, 'C', 'Date and cohort definitions')
    title(fig, 0.525, 0.457, 'D', 'Differences by drug class')
    g = forest(fig, 0.025, 0.112, 0.277, 0.17,
        ['Corrected dates', 'Original dates', 'Stable entry record', 'Alternative ingredient\nscope',
        'All forecastable\nquarters'], sensit, [RED] + [BLUE] * 4, ['D'] + ['o'] * 4, (-0.04, 0.046),
        [-0.04, -0.02, 0, 0.02, 0.04])
    g.set_xlabel('Brier difference (M3 minus M2)', labelpad=5)
    d = forest(fig, 0.53, 0.112, 0.277, 0.143,
        ['Small molecule', 'Biologic', 'Small molecule\nminus biologic'], subgroup, [BLUE, GREEN, RED],
        ['o', 's', 'D'], (-0.103, 0.11), [-0.1, -0.05, 0, 0.05, 0.1])
    d.set_xlabel('Brier difference (M3 minus M2)', labelpad=5)
    saveFigure(fig, 'FigureS1')

def s2():
    draws = readTable('Random networks')
    agg = readTable('Network intervals').set_index(['scope', 'metric'])
    assert len(draws) == 1200 and (not draws.duplicated(['replicate', 'scope', 'metric']).any())
    qs = ['All assessments', 'Direct target', 'Same-event peer']
    groups = ['All assessments\n(n = 147)', 'Direct target\n(n = 46)', 'Same-event peer\n(n = 32)']
    fig = plt.figure(figsize=(7.6, 5.7))
    for j, met in enumerate(['AUROC', 'Brier']):
        x = 0.02 + 0.505 * j
        title(fig, x, 0.95, 'AB'[j], f'{met} after target reassignment')
        ax = fig.add_axes([x + 0.07, 0.609, 0.354, 0.223])
        arr = draws.query("scope=='All assessments' and metric==@met").randomized.to_numpy()
        summ = agg.loc['All assessments', met]
        assert len(arr) == 200 and np.isclose(arr.mean(), summ.nullMean)
        hist, edges = np.histogram(arr, bins=14)
        ax.hist(arr, bins=edges, color=BLUE, edgecolor=WHITE, linewidth=0.55)
        ax.axvline(summ.nullMean, color=BLACK, lw=1.4, ls=(0, (3, 2)))
        ax.axvline(summ.observed, color=RED, lw=1.9)
        ax.set_xlabel('AUROC' if j == 0 else 'Brier score', labelpad=4)
        ax.set_ylabel('Networks', labelpad=4)
        ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.spines[['right', 'top']].set_visible(False)
        ax.tick_params(length=2.5, width=0.6)
        from matplotlib.lines import Line2D
        fig.legend(handles=[Line2D([], [], color=BLACK, ls=(0, (3, 2)), lw=1.35, label='Mean reassigned'),
            Line2D([], [], color=RED, lw=1.9, label='Original network')], loc='center left',
            bbox_to_anchor=(x + 0.055, 0.883), bbox_transform=fig.transFigure, ncol=2, handlelength=1.85,
            handletextpad=0.4, columnspacing=1.1, fontsize=8.1, borderpad=0)
        title(fig, x, 0.455, 'CD'[j], f'Paired difference in {met}')
        vals = agg.loc[[(q, met) for q in qs],
            ['observedMinusNullMean', 'pairedSamplingLower95', 'pairedSamplingUpper95']].to_numpy()
        axis = forest(fig, x + 0.005, 0.111, 0.26, 0.146, groups, vals, [BLACK, BLUE, GREEN], ['D', 'o', 's'],
            (-0.04, 0.29) if j == 0 else (-0.115, 0.01),
            [0, 0.1, 0.2] if j == 0 else [-0.1, -0.075, -0.05, -0.025, 0])
        if j == 1:
            axis.set_xticks([-0.1, -0.05, 0])
        axis.set_xlabel('Original minus mean reassigned', labelpad=5)
    saveFigure(fig, 'FigureS2')
if __name__ == '__main__':
    s1()
    s2()
