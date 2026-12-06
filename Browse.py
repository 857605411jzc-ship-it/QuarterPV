"""Build the QuarterPV review page from the assessment records and reference rankings."""
from collections import defaultdict
import csv
from datetime import date
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

def rows(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))

def groupBySignal(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["EPITT"]].append(row)
    return groups

def text(value):
    return escape(str(value), quote=True)

def dateLabel(day):
    stamp = date.fromisoformat(day)
    return f"{stamp.day} {stamp:%B %Y}"

def quarterLabel(day):
    stamp = date.fromisoformat(day)
    return f"{stamp.year} Q{(stamp.month - 1) // 3 + 1}"

def properties(record, labels):
    return "".join(f"<dt>{text(field)}</dt><dd>{text(record[field])}</dd>"
                   for field in labels if record[field])

def citation(record):
    link = record["URL"]
    address = urlsplit(link)
    if address.scheme != "https" or address.hostname != "www.ema.europa.eu":
        raise ValueError("Unexpected public source address")
    return (f'<p><a href="{text(link)}" target="sourceDocument" '
            f'rel="noreferrer">{text(record["Description"])}</a></p>')

def modelRow(model, display, inputs, key, size, probabilities, rankings):
    ranking = rankings[key, model]
    probability = float(probabilities[key, model]["Probability"])
    selection = float(ranking["Selection probability"])
    return (f'<tr><th scope="row">{text(display)}</th><td>{text(inputs)}</td>'
            f'<td>{probability:.4f}</td><td>{int(ranking["Rank"])} of {size}</td>'
            f'<td>{selection:.3f}</td></tr>')

def reviewCard(item, index, sources, documents, probabilities, rankings, groups, rosters):
    key = item["EPITT"]
    day = probabilities[key, "M0"]["Review date"]
    size = len(groups[day])
    intro = properties(item, ("Initial regulatory pathway", "Initial action",
                              "Public date of the document used", "How the model treated this referral"))
    outcome = properties(item, ("Follow-up ended", "Monthly PRAC section 1 recommendation",
                                "Outcome across the sources reviewed", "Earliest qualifying public evidence",
                                "Referral group", "Document publication date", "Regulatory procedure",
                                "Match to the original signal", "What the document reports"))
    timing = f'<p class="timing">{text(item["Document timing"])}</p>' if item["Document timing"] else ""
    context = f'<p>{text(item["Follow-up context"])}</p>' if item["Follow-up context"] else ""
    initialLinks = "".join(citation(record) for record in documents[key] if record["Stage"] == "At review")
    laterLinks = "".join(citation(record) for record in documents[key] if record["Stage"] == "During follow-up")
    counts = "".join(
        f'<tr><th scope="row">{text(source["Source"])}</th><td>{text(source["Coverage"])}</td>'
        f'<td>{text(source["Available by"])}</td></tr>' for source in sources[key])
    scores = "".join(modelRow(model, name, definition, key, size, probabilities, rankings)
                     for model, name, definition in models)
    queue = "".join(f'<li><a href="#{peer}">{text(index[peer]["Signal"])}</a></li>'
                    for peer in rosters[day])
    hidden = "" if key == "19659" else " hidden"
    return f'''<article id="card-{key}"{hidden} aria-labelledby="title-{key}">
<header><p class="kicker">{quarterLabel(day)} · EPITT {key}</p><h2 id="title-{key}" tabindex="-1">{text(item["Signal"])}</h2>
<p>{size} assessments eligible for review on {dateLabel(day)}</p></header>
<section><h3>Information available at review date</h3><dl>{intro}</dl>
{initialLinks}{timing}
<div class="tablebox"><table><thead><tr><th scope="col">Data source</th><th scope="col">Coverage</th><th scope="col">Available by</th></tr></thead><tbody>{counts}</tbody></table></div></section>
<section><h3>Quarterly ranking</h3>
<p>Each model estimates the probability of a recommendation to revise product information in section 1 of a PRAC monthly report within four quarters.</p>
<div class="tablebox"><table class="ranks"><thead><tr><th scope="col">Model</th><th scope="col">Information used</th><th scope="col">Revision probability</th><th scope="col">Rank</th><th scope="col">Top-5 selection probability</th></tr></thead><tbody>{scores}</tbody></table></div>
<p class="caption">Five review places are available each quarter. When scores tie at the cutoff, the selection probability divides the remaining places equally among the tied signals. The displayed rank uses the study’s preassigned order for ties.</p>
<details><summary>View the five signals selected by M3</summary><ol>{queue}</ol></details></section>
<details class="follow"><summary>Show the four-quarter regulatory follow-up</summary><dl>{outcome}</dl>{context}{laterLinks}</details></article>'''

models = (
    ("M0", "M0", "Earlier assessments with complete follow-up"),
    ("ROUTE", "Route only", "Initial regulatory pathway"),
    ("M1", "M1", "Regulatory history, time since drug approval and FAERS reports"),
    ("M2", "M2", "M1 plus drugs in the same ATC class or with similar structures"),
    ("M3", "M3", "M2 plus human targets and drugs sharing a target"),
)

style = """
*{box-sizing:border-box}
:root{color-scheme:light}
body{margin:0;background:white;color:#000;font:16px/1.5 Arial,sans-serif}
main{max-width:900px;margin:auto;padding:30px 18px 56px}
h1,h2,h3{font-family:'Times New Roman',Georgia,serif;line-height:1.2}
h1{margin:0 0 8px;font-size:clamp(31px,4.6vw,43px)}
h2{margin:5px 0 8px;font-size:clamp(24px,3.7vw,34px)}
h3{margin:0 0 12px;font-size:22px}
p{margin:6px 0 14px}
label{font-weight:700;display:block}
select{width:100%;font:inherit;color:#000;background:white;border:1px solid #000;border-radius:4px;padding:9px 6px;margin:5px 0 18px}
article{border:1px solid #d9d9d9;background:white;border-radius:6px;overflow:hidden}
header{border-top:4px solid #1f4e79;padding:19px 23px 14px}
header p:last-child{margin:5px 0}.kicker{margin:0;font-size:.84rem;letter-spacing:.04em;font-weight:bold}
section,.follow{padding:18px 23px;border-top:1px solid #d9d9d9}
dt{font-size:.89rem;font-weight:700}dd{margin:0 0 9px}
.tablebox{max-width:100%;overflow-x:auto}table{width:100%;border-collapse:collapse;font-family:'Times New Roman',Georgia,serif;font-size:1rem;border-top:1px solid #000;border-bottom:1px solid #000}
th,td{padding:7px 6px;text-align:left;vertical-align:top}th[scope=row]{font-weight:normal}
thead th{border-bottom:1px solid #000}.ranks td:nth-child(n+3){font-variant-numeric:tabular-nums;white-space:nowrap}
.caption,.timing,footer{font-size:.90rem}.caption{margin-top:10px}
a{color:#000;text-underline-offset:2px}summary{cursor:pointer;font-weight:700;padding:4px 0}
details{margin-top:10px}.follow{margin:0;border-left:3px solid #1b7837}
footer{margin-top:15px}li{padding:3px}
a:focus-visible,summary:focus-visible,select:focus-visible{outline:2px solid #1f4e79;outline-offset:2px}
[hidden]{display:none!important}
@media(max-width:550px){main{padding:18px 8px}section,.follow,header{padding:14px 12px}th,td{padding:5px 3px}table{font-size:.78rem}}
@media print{select,label,footer{display:none}main{max-width:none;padding:0}}
"""
navigation = """
const select = document.getElementById('signal');
function showSignal() {
  let key = window.location.hash.slice(1);
  if (!document.getElementById('card-' + key)) key = '19659';
  select.value = key;
  for (const card of document.querySelectorAll('article')) {
    card.hidden = card.id !== 'card-' + key;
    for (const disclosure of card.querySelectorAll('details')) disclosure.open = false;
  }
}
select.addEventListener('change', () => { window.location.hash = select.value; });
window.addEventListener('hashchange', () => {
  showSignal();
  document.getElementById('title-' + select.value).focus({preventScroll: true});
  document.getElementById('card-' + select.value).scrollIntoView({block:'start'});
});
showSignal();
"""

def build():
    figureBytes = Path("figures/Figures.pdf").read_bytes()
    figureAddress = "data:application/pdf," + "".join(f"%{value:02X}" for value in figureBytes)
    records = rows("cards/Assessments.csv")
    index = {row["EPITT"]: row for row in records}
    sources = groupBySignal(rows("cards/SourceAvailability.csv"))
    documents = groupBySignal(rows("cards/Documents.csv"))
    probabilities = {(r["EPITT"], r["Model"]): r for r in rows("reference/Predictions.csv")}
    rankings = {(r["EPITT"], r["Model"]): r for r in rows("reference/Allocation.csv")
                if int(r["Review capacity"]) == 5}
    expected = {(key, model) for key in index for model, name, definition in models}
    if len(index) != 147 or set(probabilities) != expected or set(rankings) != expected:
        raise ValueError("The 147 assessments require five dated predictions and five review ranks each.")
    groups = defaultdict(list)
    for key in index:
        groups[probabilities[key, "M0"]["Review date"]].append(key)
    rosters = {day: sorted(keys, key=lambda key: int(rankings[key, "M3"]["Rank"]))[:5]
               for day, keys in groups.items()}
    options = []
    articles = []
    for item in sorted(records, key=lambda r: (probabilities[r["EPITT"], "M0"]["Review date"],r["Signal"],r["EPITT"])):
        key = item["EPITT"]
        selected = " selected" if key == "19659" else ""
        day = probabilities[key, "M0"]["Review date"]
        options.append(f'<option value="{key}"{selected}>{quarterLabel(day)} · {text(item["Signal"])} · EPITT {key}</option>')
        articles.append(reviewCard(item, index, sources, documents, probabilities, rankings, groups, rosters))
    page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>QuarterPV signal review</title><style>{style}</style></head><body><main><h1>QuarterPV signal review</h1>
<p>Review an EMA safety signal using only information public at quarter end. Open the follow-up section only after reviewing the quarterly ranking.</p>
<p><a href="{figureAddress}" download="Figures_All_450DPI_Sheet.pdf">Download the eight figures (PDF)</a></p>
<label for="signal">Select a safety signal</label><select id="signal">{"".join(options)}</select>
{"".join(articles)}
<footer>QuarterPV · Regulatory documents from the European Medicines Agency (EMA). PRAC is the Pharmacovigilance Risk Assessment Committee. PSUSA is the single assessment of periodic safety update reports.</footer>
</main><script>{navigation}</script></body></html>'''
    with Path("index.html").open("w", encoding="utf-8", newline="\n") as output:
        output.write(page)
    print(f"{len(articles)} reviews written to index.html")

build()
