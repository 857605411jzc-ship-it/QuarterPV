"""Reproduce the quarterly evaluation, historical comparisons, review cards and figures."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent


def run(script, *arguments, environment=None):
    subprocess.run([sys.executable, "-B", str(root / script), *map(str, arguments)],
                   cwd=root, env=environment, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-networks", action="store_true", dest="allNetworks",
                        help="Run all 640 network replicates and repeat the quarterly fits.")
    parser.add_argument("--figures", action="store_true", help="Redraw the eight figures.")
    parser.add_argument("--workers", type=int, default=2, help="Workers per network experiment.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("At least one worker is required.")
    results = root / "results"
    run("benchmark.py", "--out", results / "benchmark")
    run("historical/replay.py", results / "historical")
    run("network/run.py", "--out", results / "network")
    run("Browse.py")
    run("rewiring/CheckEdges.py")
    if args.allNetworks:
        directory = results / "rewiring"
        for group in ("Full", "Extended", "Strict", "Index"):
            run("rewiring/Graphs.py", "--group", group, "--workers", args.workers, "--output", directory)
        run("rewiring/Compare.py", directory)
    if args.figures:
        environment = os.environ.copy()
        environment["QuarterPVFigureOutput"] = str(results / "figures")
        run("graphics/Draw.py", environment=environment)
    print("QuarterPV calculations completed.")


if __name__ == "__main__":
    main()
