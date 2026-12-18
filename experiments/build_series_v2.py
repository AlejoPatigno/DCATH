"""Names that the exploratory scripts import. The published commands only need this module to load."""
from pathlib import Path

SERIES_PATH = Path(__file__).resolve().parent / "series_v2.csv.gz"


def eligible_series(dataset, raw):
    raise NotImplementedError("The exploratory series selection is not part of this release; use the 'ids' commands in README.md.")
