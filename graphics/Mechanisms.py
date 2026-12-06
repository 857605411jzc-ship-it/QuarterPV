"""Draw the target network and quarterly review figures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
import numpy as np
from Style import readTable, parameter, saveFigure
ink = '#000000'
muted = '#000000'
lines = '#D9D9D9'
light = '#D9D9D9'
white = '#FFFFFF'
blue = '#1F4E79'
green = '#1B7837'
red = '#B2182B'
font = 'Times New Roman'
font_manager.findfont(font, fallback_to_default=False)
plt.rcParams.update({'font.family': font, 'font.size': 8.4, 'text.color': ink, 'axes.labelcolor': ink,
    'axes.edgecolor': lines, 'xtick.color': muted, 'ytick.color': muted, 'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5, 'axes.linewidth': 0.55, 'pdf.fonttype': 42, 'savefig.facecolor': 'white',
    'lines.solid_capstyle': 'round'})

def txt(a, x, y, s, size=8.5, weight='normal', ha='left', va='center', **kw):
    return a.text(x, y, s, ha=ha, va=va, fontsize=size, color=ink, fontweight=weight, transform=a.transAxes,
        linespacing=1.07, **kw)

def seg(a, x1, y1, x2, y2, color=lines, lw=0.7, **kw):
    a.plot([x1, x2], [y1, y2], color=color, lw=lw, transform=a.transAxes, clip_on=False, **kw)

def rect(a, x, y, w, h, face, edge='none', lw=0.6):
    a.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, lw=lw, transform=a.transAxes))

def box(a, x, y, w, h, face, edge=None):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.003,rounding_size=0.024', fc=face,
        ec=edge or 'none', lw=0.85, transform=a.transAxes))

def arrow(a, x1, y1, x2, y2, color=muted, style='-|>', lw=0.75):
    a.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=7, shrinkA=0, shrinkB=0,
        transform=a.transAxes, color=color, lw=lw))

def panel(f, bounds, letter, title):
    a = f.add_axes(bounds)
    a.set_axis_off()
    txt(a, 0, 1, letter, 13.0, 'bold', va='top')
    txt(a, 0.068 if bounds[2] < 0.6 else 0.035, 1, title, 10.7, 'bold', va='top')
    seg(a, 0, 0.858, 1, 0.858, lines, 0.58)
    return a

def chart(parent, x, y, w, h):
    l, b, pw, ph = parent.get_position().bounds
    a = parent.figure.add_axes((l + x * pw, b + y * ph, w * pw, h * ph))
    a.spines[['left', 'top', 'right']].set_visible(False)
    a.tick_params(axis='both', length=2.3, width=0.55, pad=2)
    return a
counts = readTable('Quarter counts')
individual = readTable('Individual contributions')
paired = readTable('Exclusion estimates')
peers = readTable('Peer reports').set_index('peerName')
case = readTable('Signal ranks').set_index('epitt')
captures = readTable('Expected captures')
info = parameter('Target network')

def figure5():
    f = plt.figure(figsize=(7.55, 7.78))
    l, r, w = (0.061, 0.531, 0.416)
    a = panel(f, [l, 0.708, w, 0.253], 'A', 'Where target evidence was available')
    scopes = [('All held-out assessments', np.ones(len(individual), bool)),
        ('Direct human target', individual.directM3.eq(1)),
        ('Same-event peer measurable', individual.targetPeerLogCases.notna()),
        ('Positive peer co-report count', individual.targetPeerLogCases.gt(0))]
    txt(a, 0.77, 0.77, 'Items', 7.6, 'bold', ha='right')
    txt(a, 0.985, 0.77, '§1 events', 7.6, 'bold', ha='right')
    for i, (label, mask) in enumerate(scopes):
        y = 0.64 - i * 0.158
        n = int(mask.sum())
        txt(a, 0, y, label, 8.2)
        txt(a, 0.77, y, str(n), 9.1, 'bold', ha='right')
        txt(a, 0.985, y, str(int(individual.loc[mask, 'y'].sum())), 9.0, ha='right')
        rect(a, 0, y - 0.064, 0.57, 0.016, light)
        rect(a, 0, y - 0.064, 0.57 * n / 147, 0.016, green)
    vmap = info['Items mapped in Reactome v75']
    txt(a, 0, 0.006,
        f"Reactome v75 mapped {vmap['Direct-target coverage']}/46 direct and {vmap['Positive same-event neighbor']}/19 positive-count items.",
        7.6)
    a = panel(f, [r, 0.708, w, 0.253], 'B', 'Network gain after checkpoint exclusion')
    for x, s, c, m in [(0, 'Full cohort', green, 'o'), (0.47, 'ICI exclusion', red, 'D')]:
        a.plot([x + 0.018], [0.765], marker=m, markersize=4.6, ls='', color=c, transform=a.transAxes)
        txt(a, x + 0.052, 0.765, s, 8.0)
    ax = chart(a, 0.465, 0.225, 0.533, 0.455)
    ax.axvline(0, c=lines, lw=0.8, ls='--')
    order = ['All assessments', 'Direct target', 'Same-event peer']
    for i, (scope, label) in enumerate(zip(order, ['All  (147 / 136)', 'Direct  (46 / 37)', 'Peer  (32 / 26)'])):
        base = 2 - i
        for run, off, c, mark in [('Primary', 0.13, green, 'o'), ('ICI exclusion', -0.13, red, 'D')]:
            d = paired[(paired.scope == scope) & (paired.analysis == run)].iloc[0]
            ax.errorbar(d.gain, base + off, xerr=[[d.gain - d.lower], [d.upper - d.gain]], fmt=mark, ms=3.6,
                c=c, capsize=2, lw=1)
        txt(a, 0.002, 0.225 + 0.455 * ((base + 0.45) / 2.9), label, 8.15)
    ax.set(ylim=(-0.45, 2.45), xlim=(-0.084, 0.112), xticks=[-0.05, 0, 0.05, 0.1],
        xticklabels=['−.05', '0', '.05', '.10'], yticks=[])
    txt(a, 0.67, 0.05, 'Brier gain (95% interval)', 7.9, ha='center')
    a = panel(f, [l, 0.394, w, 0.263], 'C', 'Individual Brier contributions')
    ax = chart(a, 0.182, 0.213, 0.79, 0.555)
    ax.spines['bottom'].set_visible(True)
    ax.axhline(0, color=muted, lw=0.8, ls='--', zorder=0)
    for start, y, c, label in [(0, 0, blue, 'No monthly §1'), (100, 1, green, 'Monthly §1')]:
        v = individual.loc[individual.y == y].sort_values('gain')
        x = np.arange(len(v)) + start
        ax.vlines(x, 0, v.gain, color=c, lw=0.38)
        ax.scatter(x, v.gain, s=3.9, c=c, zorder=3, lw=0)
    ax.set(xlim=(-3, 157), ylim=(-0.154, 0.362), yticks=[-0.1, 0, 0.1, 0.2, 0.3],
        yticklabels=['−.1', '0', '.1', '.2', '.3'], xticks=[46, 127], xticklabels=['No §1 (93)', '§1 (54)'])
    ax.set_ylabel('Item-level gain', fontsize=8, labelpad=1)
    txt(a, 0.58, 0.026, 'Assessments ordered within each endpoint group', 7.5, ha='center')
    a = panel(f, [r, 0.394, w, 0.263], 'D', 'Which outcomes supplied the gain?')
    g = individual.groupby('y')
    share = g.gain.sum() / individual.gain.sum()
    split = float(share.loc[0])
    rect(a, 0, 0.604, split - 0.002, 0.045, blue)
    rect(a, split + 0.002, 0.604, 1 - split - 0.002, 0.045, green)
    txt(a, split / 2, 0.712, f'{split:.1%}', 9.2, 'bold', ha='center')
    txt(a, (1 + split) / 2, 0.712, f'{1 - split:.1%}', 9.2, 'bold', ha='center')
    txt(a, 0, 0.505, 'Monthly §1', 7.9, 'bold')
    txt(a, 0.674, 0.505, 'Gain / 147', 7.9, 'bold', ha='right')
    txt(a, 0.99, 0.505, 'Mean Δp', 7.9, 'bold', ha='right')
    seg(a, 0, 0.455, 1, 0.455)
    for flag, desc, y, c in [(0, 'No entry  (93)', 0.375, blue), (1, 'Entry  (54)', 0.233, green)]:
        d = individual[individual.y == flag]
        txt(a, 0, y, desc, 8.4)
        txt(a, 0.674, y, f'{d.gain.sum() / len(individual):+.5f}', 8.4, ha='right')
        txt(a, 0.99, y, f'{(d.observedRefit - d.pNullMean).mean():+.5f}'.replace('-', '−'), 8.4, ha='right')
    seg(a, 0, 0.155, 1, 0.155)
    txt(a, 0, 0.061, 'Net gain', 8.6, 'bold')
    txt(a, 0.674, 0.061, f'{individual.gain.mean():+.5f}', 8.6, 'bold', ha='right')
    a = panel(f, [l, 0.054, w, 0.289], 'E', 'Shared PD-L1 evidence in 2021 Q3')
    txt(a, 0, 0.762, 'Durvalumab–arthralgia', 10.1, 'bold')
    txt(a, 0.978, 0.698, 'Recent arthralgia cases', 7.7, 'bold', ha='right')
    box(a, 0.004, 0.43, 0.287, 0.143, white, green)
    txt(a, 0.148, 0.527, 'PD-L1', 9.3, 'bold', ha='center')
    txt(a, 0.148, 0.469, 'Q9NZQ7', 7.3, ha='center')
    for y, drug in [(0.568, 'atezolizumab'), (0.33, 'avelumab')]:
        seg(a, 0.29, 0.501, 0.369, y, green, 1.25)
        box(a, 0.368, y - 0.055, 0.34, 0.11, white, blue)
        txt(a, 0.537, y, drug.capitalize(), 8.45, ha='center')
        arrow(a, 0.711, y, 0.785, y, color=blue)
        n = int(peers.loc[drug, 'pairRecent'])
        txt(a, 0.82, y, str(n), 11.5, 'bold')
    seg(a, 0.15, 0.713, 0.15, 0.573, green, 0.9)
    txt(a, 0.002, 0.22, 'Target-overlap weights = 1 for both neighbours.', 8.0)
    seg(a, 0.004, 0.095, 0.004, 0.17, green, 1.8)
    peerCounts = peers.loc[['atezolizumab', 'avelumab'], 'pairRecent'].astype(int)
    peerWeight = peers.loc[['atezolizumab', 'avelumab'], 'weight']
    peerInput = np.average(np.log1p(peerCounts), weights=peerWeight)
    assert np.isclose(peerInput, info['Durvalumab peer value'], rtol=0, atol=1e-12)
    txt(a, 0.025, 0.133,
        f'Peer input   [ln({peerCounts.iloc[0] + 1}) + ln({peerCounts.iloc[1] + 1})] / 2 = {peerInput:.5f}',
        8.35, 'bold')
    txt(a, 0.002, 0.023,
        f"Training maximum {info['Largest earlier peer value']:.5f} ({info['Training assessments with peer evidence']}/{info['Earlier training assessments']} measurable).",
        7.9)
    a = panel(f, [r, 0.054, w, 0.289], 'F', 'Exchange across the five review slots')
    txt(a, 0, 0.772, '2021 Q3  ·  19 eligible assessments', 8.25)
    ax = chart(a, 0.115, 0.18, 0.433, 0.495)
    ax.spines[['top', 'bottom', 'left', 'right']].set_visible(False)
    ax.axhspan(0.35, 5.5, color=light, lw=0)
    ax.axhline(5.5, color=green, lw=0.73, ls='--')
    ax.set(ylim=(19.8, 0), xlim=(-0.12, 1.12), xticks=[0, 1], xticklabels=['M2', 'M3'],
        yticks=[1, 5, 10, 15, 19], yticklabels=['1', '5', '10', '15', '19'])
    ax.tick_params(length=0, pad=1.9)
    for sid, c, m in [(19709, green, 'o'), (19723, red, 'D')]:
        row = case.loc[sid]
        ax.plot([0, 1], [row.m2Rank, row.m3Rank], c=c, marker=m, ms=4, lw=1.6)
    a.plot(0.572, 0.637, marker='o', ms=3.0, ls='', color=green, transform=a.transAxes)
    a.plot(0.572, 0.363, marker='D', ms=2.8, ls='', color=red, transform=a.transAxes)
    txt(a, 0.598, 0.637, 'Durvalumab', 8.7, 'bold')
    txt(a, 0.598, 0.565, 'Arthralgia', 8)
    txt(a, 0.598, 0.492, f"{case.loc[19709, 'm2Rank']} → {case.loc[19709, 'm3Rank']}", 8.8, 'bold')
    txt(a, 0.598, 0.363, 'Pregabalin', 8.7, 'bold')
    txt(a, 0.598, 0.285, 'TEN', 8.1)
    txt(a, 0.598, 0.21, f"{case.loc[19723, 'm2Rank']} → {case.loc[19723, 'm3Rank']}", 8.8, 'bold')
    txt(a, 0, 0.064, 'Both reached monthly §1 on 7 February 2022.', 7.9)
    saveFigure(f, 'Figure5')

def figure6():
    f = plt.figure(figsize=(7.55, 8.27))
    l, r, w = (0.061, 0.53, 0.418)
    a = panel(f, [l, 0.811, 0.889, 0.158], 'A', 'Replay one quarter at a time')
    for i, (head, sub) in enumerate([('Evidence at cutoff', 'PRAC entries, FAERS and\ndated ChEMBL inputs'),
        ('Fit and score', 'Train on earlier items with\ncomplete outcome windows'),
        ('Allocate review', 'Rank the current quarter;\nretain five review slots'),
        ('Ascertain outcomes', 'Search monthly §1 and\nlinked regulatory documents')]):
        x = i * 0.255
        seg(a, x + 0.001, 0.56, x + 0.219, 0.56, blue if i < 3 else red, 0.95)
        txt(a, x + 0.011, 0.648, head, 9.1, 'bold')
        txt(a, x + 0.01, 0.355, sub, 7.75)
        if i < 3:
            arrow(a, x + 0.228, 0.647, x + 0.25, 0.647, color=lines)
    seg(a, 0.008, 0.08, 0.754, 0.08, green, 1.1)
    seg(a, 0.754, 0.08, 0.988, 0.08, red, 1.1)
    txt(a, 0.38, 0.135, 'Evidence available by the forecast cutoff', 7.8, ha='center')
    txt(a, 0.881, 0.135, 'Four-quarter follow-up', 7.8, ha='center')
    txt(a, 0.999, -0.06, '440 eligible assessments  ·  293 before testing  ·  147 held out', 8.1, 'bold',
        ha='right')
    a = panel(f, [l, 0.567, w, 0.202], 'B', 'Twelve held-out quarters')
    ax = chart(a, 0.097, 0.247, 0.89, 0.49)
    x = np.arange(12)
    ax.bar(x, counts.n - counts.events, bottom=counts.events, width=0.7, color=blue)
    ax.bar(x, counts.events, width=0.7, color=green)
    ax.set(ylim=(0, 20.8), xlim=(-0.65, 11.65), yticks=[0, 10, 20], xticks=x, xticklabels=['1', '2', '3', '4'] * 3)
    ax.set_axisbelow(True)
    ax.grid(axis='y', lw=0.4, c=light)
    ax.tick_params(axis='x', length=0, pad=0.6)
    for j, year in enumerate([2021, 2022, 2023]):
        txt(a, 0.098 + 0.89 * (2.15 + 4 * j) / 12.3, 0.125, str(year), 7.6, ha='center')
    rect(a, 0.057, 0.002, 0.036, 0.052, blue)
    txt(a, 0.111, 0.028, 'No monthly §1 (93)', 7.6)
    rect(a, 0.567, 0.002, 0.036, 0.052, green)
    txt(a, 0.62, 0.028, 'Monthly §1 (54)', 7.6)
    a = panel(f, [r, 0.567, w, 0.202], 'C', 'Captured at a fixed review capacity')
    ax = chart(a, 0.272, 0.23, 0.695, 0.49)
    ax.grid(axis='x', lw=0.45, c=light)
    ax.set_axisbelow(True)
    models = ['M0', 'Route-only', 'M1', 'M2', 'M3']
    for i, m in enumerate(models):
        a3, a5 = captures.query('model==@m').sort_values('k').expected
        ax.plot([a3, a5], [4 - i] * 2, c=lines, lw=1.2)
        ax.plot(a3, 4 - i, marker='o', ms=4.1, ls='', mfc='white', mec=blue, mew=1)
        ax.plot(a5, 4 - i, marker='o', ms=4.4, ls='', color=green)
    ax.set(ylim=(-0.48, 4.48), xlim=(10, 30.5), xticks=[10, 15, 20, 25, 30], yticks=range(5),
        yticklabels=models[::-1])
    ax.tick_params(axis='y', length=0)
    txt(a, 0.02, 0.051, 'Expected §1 captures', 7.8)
    a.plot(0.574, 0.051, 'o', ms=4.5, mfc=white, mec=blue, transform=a.transAxes)
    txt(a, 0.6, 0.051, 'Top 3', 7.7)
    a.plot(0.813, 0.051, 'o', ms=4.5, color=green, transform=a.transAxes)
    txt(a, 0.84, 0.051, 'Top 5', 7.7)
    a = panel(f, [l, 0.346, w, 0.181], 'D', 'What the two endpoints capture')
    n = info['tested']
    core = info['audit']['Original referrals']
    positives = info['primary']
    more = info['audit']['Referral outcomes']['Confirmed revision']
    ext = info['audit']['Expanded referrals']
    for y, z, c, label in [(0.711, positives, green, 'Monthly §1 revision'),
        (0.536, more, red, 'Additional linked revision'),
        (0.361, ext - more, blue, 'Inconclusive after targeted review'),
        (0.186, n - positives - ext, blue, 'Outside targeted review')]:
        txt(a, 0, y, label, 8.25)
        txt(a, 0.998, y, str(z), 10, 'bold', ha='right')
        rect(a, 0, y - 0.088, 0.83, 0.029, light)
        rect(a, 0, y - 0.088, 0.83 * z / n, 0.029, c)
    txt(a, 0, 0.037, 'Documented across channels   70 / 147', 8, 'bold')
    a = panel(f, [r, 0.346, w, 0.181], 'E', 'Cross-channel document review')
    for y, num, label in [(0.681, core, 'referrals in the frozen audit set'),
        (0.474, more, 'revisions documented'), (0.267, core - more, 'inconclusive in the specified sources')]:
        txt(a, 0.008, y, str(num), 13.1, 'bold')
        txt(a, 0.151, y, label, 8.4)
    seg(a, 0, 0.141, 1, 0.141)
    txt(a, 0, 0.044, 'Expanded audit: 2 further referrals, both inconclusive.', 7.7)
    a = panel(f, [l, 0.045, 0.889, 0.26], 'F', 'Single-signal review card')
    rem = case.loc[19659]
    txt(a, 0, 0.762, 'Remdesivir–sinus bradycardia', 12.1, 'bold')
    txt(a, 0.998, 0.758, 'EPITT 19659   /   2021 Q1', 8.2, ha='right')
    for x, width, head, c in [(0, 0.323, 'At cutoff', green), (0.343, 0.281, 'Review ranks', blue),
        (0.646, 0.354, 'Outcome trail', red)]:
        seg(a, x, 0.6, x + width - 0.006, 0.6, c, 1.05)
        txt(a, x + 0.011, 0.643, head, 9, 'bold')
    txt(a, 0.01, 0.51, '31 March 2021', 9, 'bold')
    txt(a, 0.01, 0.386, 'PRAC referral public 8 March;\nPSUSA already in progress.', 8.5)
    txt(a, 0.01, 0.194, 'ChEMBL 28: no qualifying\ndirect human target.', 8.5)
    for xx, m in [(0.377, 'm1'), (0.458, 'm2'), (0.541, 'm3')]:
        txt(a, xx, 0.49, m.upper(), 7.9, ha='center')
        txt(a, xx, 0.348, str(rem[m + 'Rank']), 15, 'bold', ha='center')
    txt(a, 0.348, 0.157, '18 eligible  ·  5 review slots', 8.0)
    txt(a, 0.655, 0.51, '21 September 2021', 9, 'bold')
    txt(a, 0.655, 0.396, 'Archived PSUSA document posted;\nrevision recorded on page 2.', 8.35)
    txt(a, 0.655, 0.202, 'No monthly §1 endpoint through\n31 March 2022.', 8.35)
    seg(a, 0, 0.073, 1, 0.073)
    txt(a, 0.002, 0.001, 'Procedure PSUSA/00010840/202011', 7.6)
    txt(a, 0.998, 0.001, 'Forecast inputs and subsequent evidence are dated separately.', 7.6, ha='right')
    saveFigure(f, 'Figure6')
if __name__ == '__main__':
    figure5()
    figure6()
