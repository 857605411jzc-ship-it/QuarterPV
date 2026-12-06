"""Compare the calculated values with the recorded cohort and pathway estimates."""
from pathlib import Path
import numpy as np
import pandas as pd
from losses import table


def validate(output):
    cases=[
        ("Reference comparisons","Network comparisons",["Analysis","Coverage","Measure"],2e-12),
        ("Reference contributions","Brier contributions",["Analysis","Group"],2e-12),
        ("Reference pathway allocations","Pathway contributions",["Coverage","Classification","Identifier"],2e-12),
        ("Reference ranks","Quarterly ranks",["EPITT"],2e-6),
    ]
    count=0
    for source,name,keys,tolerance in cases:
        recorded=table(source).set_index(keys).sort_index()
        calculated=pd.read_csv(Path(output)/(name+".csv"),float_precision="round_trip").set_index(keys).sort_index()
        pd.testing.assert_index_equal(recorded.index,calculated.index)
        np.testing.assert_allclose(calculated[recorded.columns],recorded,rtol=0,atol=tolerance,equal_nan=True)
        count+=len(recorded)
    outcomes=table("Reference scores")["Additional outcome"].value_counts().to_dict()
    assert outcomes=={"Monthly recommendation":54,"Documented":16,"Inconclusive":21,"Outside targeted review":56}
    print(f"Verified {count} assessment ranks, pathway allocations and network comparison rows.")
