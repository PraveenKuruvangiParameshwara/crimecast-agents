"""Reproduce the leakage in the 2023 study: a plain lookup on the incident code, no ML.

Usage: python -m crimecast.audit <folder holding the two original CSV files>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FILES = {
    "2003-2018": ("Police_Department_Incident_Reports__Historical_2003_to_May_2018.csv", "Category", "Date"),
    "2018-2023": ("Police_Department_Incident_Reports__2018_to_Present.csv", "Incident Category", "Incident Date"),
}


def main(folder: str) -> None:
    for name, (file, cat, date) in FILES.items():
        d = pd.read_csv(Path(folder) / file, usecols=[cat, date, "Incident Code"], low_memory=False)
        d[cat] = d[cat].astype(str).str.upper()
        train = np.random.RandomState(42).rand(len(d)) < 0.7
        lookup = d[train].groupby("Incident Code")[cat].agg(lambda s: s.value_counts().index[0])
        test = d[~train]
        print(f"{name}: {len(d):,} rows")
        print(f"  lookup on incident code: {(test['Incident Code'].map(lookup) == test[cat]).mean():.2%}")
        print(f"  always guess top class:  {(test[cat] == d[train][cat].mode()[0]).mean():.2%}")
        years = pd.to_datetime(d[date], errors="coerce").dt.year.value_counts().sort_index()
        print(f"  rows per year: {years.to_dict()}")


if __name__ == "__main__":
    main(sys.argv[1])
