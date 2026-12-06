"""Reproduce target network comparisons, pathway allocations and quarterly model ranks."""
from argparse import ArgumentParser
from pathlib import Path
from losses import analyze
from pathways import allocate
from models import fitModels
from checks import validate


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    gains=analyze(output)
    allocate(output,gains)
    fitModels(output)
    validate(output)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1]/"results"/"network")
    run(parser.parse_args().out)
