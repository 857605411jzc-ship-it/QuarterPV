"""Font, graphics and export settings shared by the historical study figures."""
from pathlib import Path
import os
import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO
import fitz
import pandas as pd
import json

BLACK, BLUE, RED, GREEN = ("#000000", "#1F4E79", "#B2182B", "#1B7837")
GRAY, WHITE = ("#D9D9D9", "#FFFFFF")
home = Path(__file__).resolve().parent
output = Path(os.environ.get('QuarterPVFigureOutput', str(home.parent / 'results' / 'figures')))
output.mkdir(parents=True, exist_ok=True)
if os.environ.get('QuarterPVFonts'):
    for fontPath in Path(os.environ['QuarterPVFonts']).glob('*.ttf'):
        font_manager.fontManager.addfont(str(fontPath))
for weight in ('normal', 'bold'):
    font_manager.findfont(font_manager.FontProperties(family='Times New Roman', weight=weight),
        fallback_to_default=False)

def readTable(name):
    labels = {
        'Analysis': 'analysis',
        'Assessments': 'n',
        'Block': 'block',
        'Channel': 'channel',
        'Cohort': 'cohort',
        'Current entry eligibility': 'strictCandidateStatus',
        'Current entry rank': 'strictSliceRank',
        'Direct M3 evidence': 'directM3',
        'Drug': 'drug',
        'EPITT': 'epitt',
        'Eligibility adjusted MGPS minus chemical method in quarters': 'projectedMgpsMinusChemQuarters',
        'Estimate': 'estimate',
        'Events': 'events',
        'Expected': 'expected',
        'Explicit information request': 'regExplicitRequest',
        'Frame': 'frame',
        'Gain': 'gain',
        'Group': 'group',
        'Known case with new pair': 'oldCaseNewPairWithoutNewCaseid',
        'Log co-reports in target neighbours': 'targetPeerLogCases',
        'Lower': 'lower',
        'Lower 95 percent limit': 'lower95',
        'M1 probability': 'pM1',
        'M1 rank': 'm1Rank',
        'M2 probability': 'pM2',
        'M2 rank': 'm2Rank',
        'M3 minus M2 Brier score': 'brierDeltaM3MinusM2',
        'M3 probability': 'pM3',
        'M3 rank': 'm3Rank',
        'Mean reassigned': 'nullMean',
        'Mean reassigned probability': 'pNullMean',
        'Measured': 'measured',
        'Method': 'method',
        'Metric': 'metric',
        'Mode': 'mode',
        'Model': 'model',
        'Monthly Section 1 outcome': 'y',
        'New cases': 'anyCaseidNewToSlice',
        'New cases with fixed ranking': 'newCaseidFixed',
        'Observed': 'observed',
        'Observed minus mean reassigned': 'observedMinusNullMean',
        'Original network probability': 'observedRefit',
        'PSUR referral': 'regPsur',
        'Pair quarters with reports': 'hitPairQuarters',
        'Paired lower 95 percent limit': 'pairedSamplingLower95',
        'Paired upper 95 percent limit': 'pairedSamplingUpper95',
        'Pairs with action within four quarters': 'documentedAction4qHits',
        'Pairs with new reports': 'novelCaseidHits',
        'Peer name': 'peerName',
        'Period': 'period',
        'Preferred term': 'ptName',
        'Prior case and pair only': 'samePairUpdatesOnly',
        'Published MGPS minus chemical method in quarters': 'publishedMgpsMinusChemQuarters',
        'Quarter': 'quarter',
        'Quarter end': 'landmark',
        'Randomized': 'randomized',
        'Rankable pairs': 'nRankable',
        'Receipt quarter': 'sourceQuarter',
        'Recent co-reports': 'pairRecent',
        'Reference': 'reference',
        'Release date': 'availableBy',
        'Replicate': 'replicate',
        'Review capacity': 'k',
        'Sample': 'sample',
        'Scope': 'scope',
        'Selection': 'selection',
        'Source': 'source',
        'Status': 'status',
        'Threshold': 'threshold',
        'Upper': 'upper',
        'Upper 95 percent limit': 'upper95',
        'Weight': 'weight',
    }
    return pd.read_csv(home / 'data' / (name + '.csv')).rename(columns=labels)

def parameter(name):
    return json.loads((home / 'data' / 'Counts and dates.json').read_text(encoding='utf-8'))[name]

def applyStyle():
    mpl.rcParams.update({'font.family': 'Times New Roman', 'font.size': 8.5, 'text.color': BLACK,
        'axes.labelcolor': BLACK, 'axes.titlecolor': BLACK, 'axes.edgecolor': BLACK, 'axes.linewidth': 0.55,
        'xtick.color': BLACK, 'ytick.color': BLACK, 'figure.facecolor': WHITE, 'axes.facecolor': WHITE,
        'savefig.facecolor': WHITE, 'legend.labelcolor': BLACK, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.transparent': False, 'hatch.linewidth': 0.38})

def swatch(fig, x, y, color):
    width = 0.0105
    fig.add_artist(Rectangle((x, y - width * 0.36), width, width * 0.72, transform=fig.transFigure,
        facecolor=color, edgecolor='none'))

def saveFigure(fig, name):
    fig.canvas.draw()
    for label in fig.findobj(match=Text):
        label.set_color(BLACK)
        label.set_fontfamily('Times New Roman')
    fig.canvas.draw()
    stream = BytesIO()
    fig.savefig(stream, format='pdf', dpi=450, metadata={'Creator': None, 'Producer': None, 'CreationDate': None})
    with fitz.open(stream=stream.getvalue(), filetype='pdf') as source, fitz.open() as dest:
        dest.insert_pdf(source)
        dest.save(output / (name + '.pdf'), no_new_id=True, garbage=4, deflate=True)
    stream = BytesIO()
    fig.savefig(stream, format='png', dpi=450)
    stream.seek(0)
    with Image.open(stream) as source:
        rgb = source.convert('RGB')
    rgb.save(output / (name + '.png'), dpi=(450, 450), optimize=True)
    rgb.save(output / (name + '.tif'), dpi=(450, 450), compression='tiff_lzw')
    plt.close(fig)

def export(fig, folder, number):
    saveFigure(fig, 'Figure' + str(number))
