"""Resolve the published snapshot or a locally generated pipeline run for Dash."""
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORE_RAW = PROJECT_ROOT / "data" / "raw" / "store.csv"

run_directory = os.getenv("ROSSMANN_OUTPUT_DIR")
if run_directory:
    output = Path(run_directory)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    DATA_PROCESSED = output / "data" / "processed"
    METRICS_DIR = output / "reports" / "metrics"
else:
    DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
    METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

TRAIN_MERGED = DATA_PROCESSED / "train_merged.csv"
