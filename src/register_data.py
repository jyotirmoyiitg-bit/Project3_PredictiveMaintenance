"""Register and validate the engine predictive-maintenance dataset.

Checks that data/engine_data.csv has the expected columns and valid values,
prints a summary, and writes a small registry record (data/dataset_registry.json)
that identifies the exact file version that was registered.

Exits with status 1 if any check fails, so a CI workflow stops at this step.

Usage (from the repository root):
    python src/register_data.py
    python src/register_data.py --data path/to/other.csv --no-registry
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO_ROOT / "data" / "engine_data.csv"
DEFAULT_REGISTRY = REPO_ROOT / "data" / "dataset_registry.json"

TARGET = "Engine Condition"
FEATURES = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
]
EXPECTED_COLUMNS = FEATURES + [TARGET]
VALID_TARGET_VALUES = {0, 1}

# Physically plausible upper limits. Values above these are reported as
# possible sensor faults (warnings, not failures); cleaning is decided in
# data preparation.
PLAUSIBLE_MAX = {
    "Engine rpm": 8000,      # RPM
    "Coolant temp": 120,     # degC, liquid-cooled engine
    "lub oil temp": 150,     # degC
}


def sha256_of(path: Path) -> str:
    """SHA-256 of the file with line endings normalised to LF.

    Git may check the CSV out with CRLF on Windows and LF on Linux; normalising
    makes the fingerprint identical on every platform for the same data.
    """
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def validate(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for the loaded dataset."""
    errors: list[str] = []
    warnings: list[str] = []

    if df.empty:
        errors.append("Dataset has no rows.")
        return errors, warnings

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    unexpected_cols = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing_cols:
        errors.append(f"Missing expected columns: {missing_cols}")
    if unexpected_cols:
        errors.append(f"Unexpected columns: {unexpected_cols}")
    if not missing_cols and not unexpected_cols and list(df.columns) != EXPECTED_COLUMNS:
        warnings.append("Columns are present but in a different order than expected.")

    present = [c for c in EXPECTED_COLUMNS if c in df.columns]

    non_numeric = [c for c in present if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        errors.append(f"Non-numeric columns (expected numeric): {non_numeric}")

    numeric = [c for c in present if c not in non_numeric]

    if TARGET in numeric:
        bad_target = {v.item() for v in df[TARGET].dropna().unique()} - VALID_TARGET_VALUES
        if bad_target:
            errors.append(f"'{TARGET}' has values outside {sorted(VALID_TARGET_VALUES)}: {sorted(bad_target)}")
        if df[TARGET].nunique(dropna=True) < 2:
            errors.append(f"'{TARGET}' has only one class; cannot train a classifier.")

    negatives = {c: int((df[c] < 0).sum()) for c in numeric if (df[c] < 0).any()}
    if negatives:
        errors.append(f"Negative values found (sensor readings must be >= 0): {negatives}")

    nulls = {c: int(n) for c, n in df[present].isna().sum().items() if n}
    if nulls:
        warnings.append(f"Missing values (handle in data preparation): {nulls}")

    n_dups = int(df.duplicated().sum())
    if n_dups:
        warnings.append(f"{n_dups} duplicate rows (handle in data preparation).")

    for col, limit in PLAUSIBLE_MAX.items():
        if col in numeric:
            n_over = int((df[col] > limit).sum())
            if n_over:
                warnings.append(
                    f"{n_over} row(s) with '{col}' > {limit} (max {df[col].max():.2f}); possible sensor fault."
                )

    return errors, warnings


def print_summary(df: pd.DataFrame, path: Path) -> None:
    line = "=" * 72
    print(line)
    print("DATASET REGISTRATION SUMMARY")
    print(line)
    print(f"File     : {path}")
    print(f"Rows     : {len(df):,}")
    print(f"Columns  : {df.shape[1]}")
    print(f"Duplicates: {int(df.duplicated().sum())}")

    print("\nColumn overview:")
    overview = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "unique": df.nunique(),
        }
    )
    print(overview.to_string())

    numeric_features = [c for c in FEATURES if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if numeric_features:
        print("\nDescriptive statistics (features):")
        with pd.option_context("display.float_format", "{:,.3f}".format, "display.width", 120):
            print(df[numeric_features].describe().T.to_string())

    if TARGET in df.columns:
        counts = df[TARGET].value_counts().sort_index()
        dist = pd.DataFrame({"count": counts, "percent": (counts / counts.sum() * 100).round(2)})
        dist.index.name = TARGET
        print("\nTarget distribution (0 = normal, 1 = faulty / needs maintenance):")
        print(dist.to_string())


def build_registry(df: pd.DataFrame, path: Path) -> dict:
    counts = df[TARGET].value_counts().sort_index()
    try:
        file_label = path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        file_label = path.name
    return {
        "dataset": "engine_data",
        "file": file_label,
        "sha256_lf_normalised": sha256_of(path),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "features": FEATURES,
        "target": TARGET,
        "target_distribution": {str(int(k)): int(v) for k, v in counts.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="CSV file to register")
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY, help="where to write the registry JSON")
    parser.add_argument("--no-registry", action="store_true", help="validate only; do not write the registry JSON")
    args = parser.parse_args(argv)

    if not args.data.is_file():
        print(f"ERROR: dataset not found at {args.data}", file=sys.stderr)
        return 1

    try:
        df = pd.read_csv(args.data)
    except Exception as exc:  # unreadable or malformed CSV
        print(f"ERROR: could not read {args.data}: {exc}", file=sys.stderr)
        return 1

    print_summary(df, args.data)
    errors, warnings = validate(df)

    print("\nValidation:")
    for w in warnings:
        print(f"  WARNING: {w}")
    for e in errors:
        print(f"  ERROR  : {e}")

    if errors:
        print(f"\nRESULT: FAILED ({len(errors)} error(s), {len(warnings)} warning(s))")
        return 1

    print(f"  All {len(EXPECTED_COLUMNS)} expected columns present; types and values valid.")

    if not args.no_registry:
        registry = build_registry(df, args.data)
        args.registry.parent.mkdir(parents=True, exist_ok=True)
        args.registry.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
        print(f"\nRegistry written: {args.registry}")
        print(f"  sha256 (LF-normalised): {registry['sha256_lf_normalised']}")

    print(f"\nRESULT: PASSED ({len(warnings)} warning(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
