"""Prepare the engine dataset for modelling.

Loads data/engine_data.csv from the repository, validates it with the
registration contract, cleans it, makes a stratified train/test split and saves
data/train.csv and data/test.csv.

Cleaning rules (decided in the EDA, notebook sections 4-7):
  * rename columns to snake_case
  * drop duplicate rows and rows with missing values (none expected; kept as a safeguard)
  * drop physically implausible readings: coolant temperature above 120 degC
    (sensor fault; 1 row in the current data)
  * keep all six sensors: there is no ID or leakage column and no redundancy
  * keep near-zero pressures and long real tails (they carry signal or are
    ordinary operating extremes)

Exits with status 1 if the raw data fails validation, so a CI workflow stops.

Usage (from the repository root):
    python src/prepare_data.py
    python src/prepare_data.py --test-size 0.25 --random-state 7 --out-dir data
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

import register_data

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO_ROOT / "data" / "engine_data.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "data"

RENAME = {
    "Engine rpm": "engine_rpm",
    "Lub oil pressure": "lub_oil_pressure",
    "Fuel pressure": "fuel_pressure",
    "Coolant pressure": "coolant_pressure",
    "lub oil temp": "lub_oil_temp",
    "Coolant temp": "coolant_temp",
    "Engine Condition": "engine_condition",
}
TARGET = "engine_condition"
FEATURES = [c for c in RENAME.values() if c != TARGET]

COOLANT_TEMP_MAX = 120.0  # degC; above this a liquid-cooled engine reading is treated as a sensor fault
TEST_SIZE = 0.2
RANDOM_STATE = 42


class DataValidationError(RuntimeError):
    """Raised when the raw data does not meet the registration contract."""


def load_raw(path: Path = DEFAULT_DATA) -> pd.DataFrame:
    """Load the raw CSV and enforce the registration contract."""
    df = pd.read_csv(path)
    errors, _ = register_data.validate(df)
    if errors:
        raise DataValidationError("; ".join(errors))
    return df


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename the original CSV headers to snake_case."""
    return df.rename(columns=RENAME)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the cleaning rules. Returns the cleaned frame and a report of rows removed."""
    report = {"rows_in": int(len(df))}

    out = df[FEATURES + [TARGET]]  # keep only modelling columns, in a fixed order

    n = len(out)
    out = out.drop_duplicates()
    report["dropped_duplicates"] = n - len(out)

    n = len(out)
    out = out.dropna()
    report["dropped_missing"] = n - len(out)

    n = len(out)
    out = out[out["coolant_temp"] <= COOLANT_TEMP_MAX]
    report["dropped_implausible_coolant_temp"] = n - len(out)

    out = out.reset_index(drop=True)
    report["rows_out"] = int(len(out))
    report["columns"] = list(out.columns)
    return out, report


def split(df: pd.DataFrame, test_size: float = TEST_SIZE,
          random_state: int = RANDOM_STATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split that preserves the class ratio."""
    train, test = train_test_split(df, test_size=test_size, random_state=random_state,
                                   stratify=df[TARGET])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def save_splits(train: pd.DataFrame, test: pd.DataFrame,
                out_dir: Path = DEFAULT_OUT_DIR) -> tuple[Path, Path]:
    """Write train.csv and test.csv to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path, test_path = out_dir / "train.csv", out_dir / "test.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    return train_path, test_path


def split_summary(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Rows and class balance of each split."""
    rows = [{"rows": len(part),
             "normal_0": int((part[TARGET] == 0).sum()),
             "faulty_1": int((part[TARGET] == 1).sum()),
             "faulty_share": part[TARGET].mean()}
            for part in (train, test)]
    return pd.DataFrame(rows, index=["train", "test"])


def prepare(data_path: Path = DEFAULT_DATA, out_dir: Path | None = DEFAULT_OUT_DIR,
            test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    """Run the full preparation. Returns (train, test, report). Skips saving if out_dir is None."""
    raw = load_raw(data_path)
    cleaned, report = clean(rename_columns(raw))
    train, test = split(cleaned, test_size, random_state)
    report.update({"test_size": test_size, "random_state": random_state,
                   "train_rows": int(len(train)), "test_rows": int(len(test))})
    if out_dir is not None:
        train_path, test_path = save_splits(train, test, out_dir)
        report.update({"train_path": str(train_path), "test_path": str(test_path)})
    return train, test, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="raw CSV to prepare")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="where to write train.csv and test.csv")
    parser.add_argument("--test-size", type=float, default=TEST_SIZE, help="test fraction (default 0.2)")
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE, help="split seed (default 42)")
    args = parser.parse_args(argv)

    if not 0 < args.test_size < 1:
        print("ERROR: --test-size must be between 0 and 1", file=sys.stderr)
        return 1
    if not args.data.is_file():
        print(f"ERROR: dataset not found at {args.data}", file=sys.stderr)
        return 1

    try:
        train, test, report = prepare(args.data, args.out_dir, args.test_size, args.random_state)
    except DataValidationError as exc:
        print(f"ERROR: raw data failed validation: {exc}", file=sys.stderr)
        return 1

    line = "=" * 72
    print(line)
    print("DATA PREPARATION SUMMARY")
    print(line)
    print(f"Rows in                       : {report['rows_in']:,}")
    print(f"Dropped duplicates            : {report['dropped_duplicates']}")
    print(f"Dropped missing values        : {report['dropped_missing']}")
    print(f"{f'Dropped coolant temp > {COOLANT_TEMP_MAX:g}':<30}: {report['dropped_implausible_coolant_temp']}")
    print(f"Rows out                      : {report['rows_out']:,}")
    print(f"Columns                       : {', '.join(report['columns'])}")
    print(f"Split                         : test_size={args.test_size}, random_state={args.random_state}, stratified")
    print("\nSplit summary:")
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(split_summary(train, test).to_string())
    print(f"\nSaved: {report['train_path']}")
    print(f"Saved: {report['test_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
