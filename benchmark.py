"""Fit the quarterly models, evaluate their predictions and compare the results."""
import argparse
from pathlib import Path
from methods import readStudy, readTable, saveTable, fitModels, evaluate, otherProcedures
from verification import verify, verifyIntervals


def main():
    parser = argparse.ArgumentParser(description='Evaluate predictions for quarterly safety signal review.')
    parser.add_argument('--predictions', type=Path, help='Score an external CSV with one row per assessment and model.')
    parser.add_argument('--out', type=Path, default=Path('results'), help='Directory for the result tables.')
    options = parser.parse_args()
    root = Path(__file__).resolve().parent
    out = options.out
    protected = [root / name for name in ('reference', 'data', 'cards', 'evidence', 'network', 'rewiring', 'figures')]
    if out.resolve() == root or any(path in (out.resolve(), *out.resolve().parents) for path in protected):
        parser.error('Choose a result directory outside the input directories.')
    study = readStudy(root)
    predictors, labels, terms, quarters, ties = study
    source = options.predictions or root / 'reference' / 'Predictions.csv'
    predictions = readTable(source)
    tables = evaluate(predictions, labels, quarters, ties)
    tables.update(otherProcedures(root, tables['Allocation']))
    if not options.predictions:
        refitted = list(fitModels(predictors, labels, terms, quarters))
        messages = verify(root, study, predictions, refitted, tables)
        from resampling import intervals
        uncertainty = intervals(predictions, labels, quarters)
        verifyIntervals(root, uncertainty)
        tables.update(uncertainty)
        tables['RefittedPredictions'] = refitted
        for message in messages:
            print(message)
    for name, rows in tables.items():
        path = Path(name + '.csv')
        fields = None if rows else list(readTable(root / 'reference' / path)[0])
        saveTable(out / path, rows, fields)
    print(f'Wrote {len(tables)} tables to {out}')


if __name__ == '__main__':
    main()
