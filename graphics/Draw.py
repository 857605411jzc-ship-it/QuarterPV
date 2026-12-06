"""Draw the eight figures and the combined figure sheet from the accompanying tables."""
from pathlib import Path
import os
import subprocess
import sys

import fitz

directory = Path(__file__).resolve().parent
for script in ("Reporting.py", "Procedures.py", "Mechanisms.py", "Sensitivity.py"):
    subprocess.run([sys.executable, "-B", str(directory / script)], check=True)

output = Path(os.environ.get("QuarterPVFigureOutput", str(directory.parent / "results" / "figures")))
with fitz.open() as sheet:
    for number in ("1", "2", "3", "4", "5", "6", "S1", "S2"):
        with fitz.open(output / ("Figure" + number + ".pdf")) as figure:
            sheet.insert_pdf(figure)
    sheet.save(output / "Figures.pdf", garbage=4, deflate=True, no_new_id=True)
