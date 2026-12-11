"""Run the Rossmann pipeline without overwriting the published input snapshots.

Examples:
    python main.py --output-dir outputs
    python main.py --stage predict --output-dir outputs
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "data", "analytics", "train", "predict"),
                        default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent
    output = args.output_dir.resolve()
    # Prevent accidental writes to the tracked dataset or published reports.
    protected = [root / name for name in ("data", "src", "notebooks", "reports",
                                          "database", "tests", ".git")]
    if output == root or any(output == p or p in output.parents for p in protected):
        parser.error("Use a separate output directory (for example outputs/).")
    raw = root / "data/raw"
    processed = output / "data/processed"
    db = output / "database/retail.db"
    reports = output / "reports"
    models = output / "models"
    metrics = reports / "metrics"

    if args.stage in ("all", "data"):
        from src.data_understanding import profile_data
        from src.data_cleaning import clean_data
        from src.database import build_database

        profile_data(raw)
        clean_data(raw, processed)
        build_database(processed, db)

    if args.stage in ("all", "analytics", "train", "predict"):
        required = [processed / "train_merged.csv", processed / "test_merged.csv"]
        if not all(path.is_file() for path in required):
            parser.error("Processed inputs missing: run --stage data with this output directory first.")

    if args.stage in ("all", "analytics"):
        from src.analytics import run_analytics

        result = run_analytics(processed, reports)
        print(f"Analytics figures: {len(result['figures'])}")

    if args.stage in ("all", "train"):
        from src.train import train_models

        result = train_models(processed, raw, models, metrics)
        print(result["model_comparison"].to_string(index=False))
        print(f"Selected model: {result['selected_model']}")

    if args.stage == "predict":
        from src.predict import generate_test_predictions

        if not (models / "selected_model.joblib").is_file():
            parser.error("Saved model missing: run --stage train with this output directory first.")
        submission = generate_test_predictions(processed, raw, models, metrics)
        print(f"Forecast rows: {len(submission):,}")

    print(f"Completed stage {args.stage}. Outputs: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
