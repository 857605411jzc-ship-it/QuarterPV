# QuarterPV

## Files

| Location | Contents |
| --- | --- |
| `data/` | The 440 dated EMA assessments, predictor definitions, quarterly assignments, model terms and ordering of tied scores |
| `reference/` | The 735 recorded predictions for the 147 held-out assessments, quarterly rankings, decision curves and performance estimates |
| `evidence/` | Dates of source releases, regulatory records, cross-channel adjudications and document links |
| `cards/`, `index.html`, `Browse.py` | The text and sources for each review, the offline page and the program that rebuilds it |
| `historical/` | Spontaneous-report counts, two dated trial records per study, US label review, chemical-neighbour counts, posterior estimates and quarterly comparisons |
| `network/` | Observed and random-network predictions, protein evidence, pathway membership and programs for fitting and attributing the network scores |
| `rewiring/` | Dated drug–protein graphs, model inputs and programs for generating degree-preserving random networks |
| `graphics/`, `figures/` | Plotting tables and programs, and the eight finished figures in PNG, TIFF and vector PDF |
| `benchmark.py`, `reproduce.py` | External scoring and the complete reproduction command |
| `Attribution.md`, `LICENSE` | Data sources, source-specific terms and the software licence |

## Environment

Use Python 3.12. The package versions used for verification are listed in `requirements.txt`. From the directory containing this README, install them with:

```text
python -m pip install -r requirements.txt
```

Drawing the figures requires Times New Roman regular and bold. Install the fonts on the computer or set the environment variable `QuarterPVFonts` to a directory containing licensed TrueType copies. Reading the supplied figures and cards requires no Python installation.

## Reproduce the study

```text
python -B reproduce.py --all-networks --figures
```

This command fits the quarterly models, scores the held-out assessments, reconstructs the historical comparisons, recalculates the network results, rebuilds the review page and redraws the figures. It runs 640 random-network replicates across dated graph snapshots. Of these, 200 use the primary settings, 40 use longer rewiring, 200 exclude checkpoint inhibitors from both the assessment set and the graph, and 200 exclude only their assessments. Each experiment checks the reconstructed probabilities against its archived predictions. To change the number of parallel processes, add `--workers 4`.

Results are written under `results/`. The review page is rebuilt at `index.html`. Running `python -B reproduce.py` uses the supplied predictions for the random networks and skips figure drawing. Both commands use the dated data in the package. Downloading the complete source databases, adjudicating regulatory text and extracting the original reporting files are upstream work. Source dates and evidence links identify the material used for those steps. To check the extracted files against the accompanying audit record, use `python -B Integrity.py path-to-record`.

To evaluate a new set of predictions:

```text
python -B benchmark.py --predictions predictions.csv --out results/external
```

Include one row per held-out assessment and model. Use these column names in the CSV: `EPITT`, `Review date`, `Model`, `Probability`, `Evidence cutoff`. Dates use year-month-day format. Enter the public date of the latest evidence used and a probability between zero and one. Each model must cover the same 147 assessments.

## Data fields and comparisons

| Field | Meaning |
| --- | --- |
| EPITT | EMA identifier linking a signal to its initial review, quarterly predictors, later documents and scores |
| Review date | Quarter end of the first eligible public assessment. Predictors use evidence available by that date. |
| Follow-up end | End of the fourth subsequent quarter. An assessment can enter training once this entire interval has elapsed. |
| Monthly recommendation | One when a qualifying recommendation appeared in section 1 of a PRAC monthly report within the follow-up interval. Zero otherwise. |
| Additional outcome | Coding for later documentary review. The held-out set contains 54 monthly recommendations. Of the other 93 assessments, 16 had a documented revision in another channel, 21 had inconclusive targeted review and 56 were outside that review. |
| Model | M0 uses the event frequency in mature training assessments. ROUTE estimates risk from the entry pathway. M1 uses regulatory history, drug age and spontaneous reports. M2 adds ATC and chemical neighbours. M3 adds direct human targets and same-event reports in drugs sharing those targets. |
| Rank | Within-quarter position. Ties in the fixed list use the recorded ordering. The selection probability at a tied boundary allocates the remaining places equally among tied assessments. |
| Brier contribution | Mean squared loss across random networks minus the squared loss for the observed network, for the same assessment. A positive value favours the observed network. |
| Protein and pathway | UniProt identifiers and archived Reactome release 75 pathway identifiers. After prediction, the item-level Brier difference is allocated across direct targets for 46 assessments. Within those, 19 assessments have positive same-event reports in neighbours. Their shared proteins and pathways receive proportional allocations. |

`data/FieldDefinitions.csv` defines all 16 predictors. `data/ModelInputs.csv` gives their source, availability date and measurement fields. The quarter-specific file identifies training and held-out items. Missing source evidence can trigger reuse of the preceding model. Performance outputs include AUROC, average precision, Brier score, fixed-capacity review and decision-curve net benefit. Intervals for pooled performance, calibration, paired comparisons, review capacity and decision curves use 2,000 two-stage resamples of quarters and assessments with seed 84017. Separate within-quarter intervals retain each quarter’s fixed capacity.

The historical comparisons use quarterly report counts, trial summaries from two dated records per study, counts for a target drug and its chemical neighbours, and dated regulatory decisions. Local trial codes link matching arms and event descriptions across the two sampled records for a study. They can be traced through the trial identifier, record dates and recorded source hashes. The chemical comparison reports both estimates for each item. The archived R fit supplies the ranked probabilities. The independent SciPy fit can be recreated from the counts. At the 0.05 threshold the original solvers differ on one observation in the first three quarters and three in the fourth quarter. For a fresh run of the primary solver in an R installation, run `Rscript historical/primary.R` from this directory. It uses base R and writes each estimate, the absolute difference from the archived primary estimate and the convergence code.

Random-network comparisons preserve the degrees of both drugs and proteins. The full rerun compares the held-out probabilities directly, then compares AUROC both at stored precision and with probabilities rounded to 12 decimal places for tied scores. The recorded cross-platform tolerance allows an absolute probability difference of 0.000005. Primary estimates use the archived scores. The package provides the observed graph, the eligibility and missingness rules, the seeds and the individual network scores. The figures are rendered from the fixed plotting tables in `graphics/data/`. The recalculated estimates are written separately for comparison.

## Review cards

For offline use, open `index.html` in a browser. Select a signal, review its information at quarter end, then open its follow-up section. Links to source documents need an internet connection. Use “Download the eight figures (PDF)” at the top of the page to save the original eight-page figure sheet, including offline. Its bytes match the scientific figure sheet listed in the audit record. To rebuild this page alone, run `python -B Browse.py` from the package root.

For GitHub Pages, put `index.html` in the root of the publishing branch. In repository Settings, open Pages, choose “Deploy from a branch”, select that branch and `/(root)`, and save. Open the site address shown in Pages. The single HTML file contains the full review interface and all 147 cards.
