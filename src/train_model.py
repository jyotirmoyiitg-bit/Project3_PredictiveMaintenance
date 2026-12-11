"""Train, tune and track engine-condition classifiers.

Loads data/train.csv and data/test.csv (written by prepare_data.py, or
downloaded as the `splits` artifact in CI), tunes six tree-based candidates
plus a majority-class baseline, logs every trial to MLflow, and saves the best
model with its metadata to models/.

Method:
  * tuning: RandomizedSearchCV over each candidate's grid with
    StratifiedKFold(5, shuffle, seed 42), on the training split only
  * selection metric: cross-validated ROC-AUC. F1 at the 0.5 cut-off is not
    used for selection because the "always faulty" baseline already scores
    F1 = 0.773 on this 63%-faulty data, which no model beats at 0.5
  * operating threshold: chosen on out-of-fold training probabilities as the
    cut-off with the highest precision that still keeps recall >= the target
    (default 0.90). A missed failure costs far more than an extra inspection
  * the test split is used once, for reporting; it plays no part in selection

MLflow layout (local, git-ignored): mlruns/mlflow.db + mlruns/artifacts.
One parent run per candidate (best parameters, CV mean/std, test metrics) with
one nested child run per tried parameter set (all tuned parameters, CV scores).

Outputs:
  models/best_model.joblib     fitted best estimator (pickle; tied to the platform it was written on)
  models/best_model_xgb.ubj    the same model in XGBoost's portable format, written only when
                               the best model is XGBoost (a pickled booster trained on the
                               Linux runner could not be loaded on Windows); the app loads this
  models/model_metadata.json   features, threshold, metrics, versions
  models/model_comparison.csv  one row per candidate

Usage (from the repository root):
    python src/train_model.py
    python src/train_model.py --quick                  # small search, for smoke tests
    python src/train_model.py --models xgboost random_forest --target-recall 0.95
    mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              GradientBoostingClassifier, RandomForestClassifier)
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (ParameterGrid, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_validate)
from sklearn.tree import DecisionTreeClassifier
import xgboost
from xgboost import XGBClassifier

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402  (after the environment setting above)

from prepare_data import FEATURES, RANDOM_STATE, TARGET

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
DEFAULT_MLRUNS_DIR = REPO_ROOT / "mlruns"
REGISTRY = REPO_ROOT / "data" / "dataset_registry.json"

MODEL_FILE = "best_model.joblib"
PORTABLE_XGB_FILE = "best_model_xgb.ubj"

EXPERIMENT = "engine-predictive-maintenance"
CV_FOLDS = 5
SELECTION_METRIC = "roc_auc"
TARGET_RECALL = 0.90
BASELINE = "baseline"
SCORING = ["roc_auc", "average_precision", "f1", "recall", "precision", "accuracy"]


# --------------------------------------------------------------------------- candidates

def candidates(random_state: int = RANDOM_STATE) -> dict[str, tuple]:
    """name -> (estimator, parameter grid, number of random-search draws).

    Estimators run single-threaded; parallelism is across CV fits instead.
    """
    rs = random_state
    return {
        "decision_tree": (
            DecisionTreeClassifier(random_state=rs),
            {"max_depth": [3, 4, 5, 6, 8, 10, None],
             "min_samples_leaf": [1, 10, 25, 50, 100, 200],
             "criterion": ["gini", "entropy"],
             "class_weight": [None, "balanced"]},
            30),
        "bagging": (
            BaggingClassifier(DecisionTreeClassifier(random_state=rs), random_state=rs),
            {"n_estimators": [50, 100, 200],
             "max_samples": [0.5, 0.8, 1.0],
             "max_features": [0.5, 0.8, 1.0],
             "estimator__min_samples_leaf": [1, 10, 30]},
            12),
        "random_forest": (
            RandomForestClassifier(random_state=rs),
            {"n_estimators": [100, 200, 300],
             "max_depth": [None, 6, 10, 15],
             "min_samples_leaf": [1, 5, 10, 20, 40],
             "max_features": ["sqrt", 0.5],  # 1.0 would duplicate the bagging candidate
             "class_weight": [None, "balanced"]},
            15),
        "adaboost": (
            AdaBoostClassifier(DecisionTreeClassifier(max_depth=1, random_state=rs), random_state=rs),
            {"n_estimators": [50, 100, 200, 400],
             "learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
             "estimator__max_depth": [1, 2, 3]},
            12),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=rs),
            {"n_estimators": [100, 200, 300],
             "learning_rate": [0.02, 0.05, 0.1],
             "max_depth": [2, 3, 4],
             "subsample": [0.7, 0.85, 1.0],
             "min_samples_leaf": [1, 20, 50]},
            12),
        "xgboost": (
            XGBClassifier(random_state=rs, n_jobs=1, eval_metric="logloss", tree_method="hist"),
            {"n_estimators": [100, 200, 300, 500],
             "learning_rate": [0.01, 0.03, 0.05, 0.1],
             "max_depth": [2, 3, 4, 5, 6],
             "subsample": [0.7, 0.85, 1.0],
             "colsample_bytree": [0.6, 0.8, 1.0],
             "min_child_weight": [1, 5, 10],
             "reg_lambda": [1, 5]},
            20),
    }


# --------------------------------------------------------------------------- data

def load_splits(data_dir: Path = DEFAULT_DATA_DIR):
    """Return X_train, y_train, X_test, y_test with columns in prepare_data.FEATURES order."""
    out = []
    for name in ("train", "test"):
        path = data_dir / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run src/prepare_data.py first")
        df = pd.read_csv(path)
        missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
        if missing:
            raise ValueError(f"{path.name} is missing columns: {missing}")
        out += [df[FEATURES], df[TARGET].astype(int)]
    return tuple(out)


# --------------------------------------------------------------------------- metrics

def classification_metrics(y_true, proba, threshold: float) -> dict:
    """Threshold-free (ROC-AUC, PR-AUC) and thresholded metrics plus the confusion matrix."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def choose_threshold(y_true, proba, target_recall: float = TARGET_RECALL) -> float:
    """Highest-precision cut-off whose recall is still >= target_recall."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    # precision/recall have one more entry than thresholds; drop the final (recall = 0) point
    ok = recall[:-1] >= target_recall
    if not ok.any():
        return float(thresholds.min())
    best = np.argmax(np.where(ok, precision[:-1], -1.0))
    return float(thresholds[best])


# --------------------------------------------------------------------------- MLflow

def setup_mlflow(mlruns_dir: Path = DEFAULT_MLRUNS_DIR, tracking_uri: str | None = None) -> str:
    """Point MLflow at a local SQLite store (or tracking_uri) and select the experiment."""
    if tracking_uri is None:
        mlruns_dir.mkdir(parents=True, exist_ok=True)
        tracking_uri = f"sqlite:///{(mlruns_dir / 'mlflow.db').resolve().as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        artifacts = (mlruns_dir / "artifacts").resolve()
        artifacts.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(EXPERIMENT, artifact_location=artifacts.as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return tracking_uri


def git_commit() -> str:
    """Commit being trained (GITHUB_SHA in CI, otherwise git rev-parse)."""
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def dataset_hash() -> str:
    try:
        return json.loads(REGISTRY.read_text(encoding="utf-8"))["sha256_lf_normalised"]
    except (OSError, KeyError, ValueError):
        return "unknown"


def _log_prefixed(prefix: str, metrics: dict) -> None:
    mlflow.log_metrics({f"{prefix}{k}": float(v) for k, v in metrics.items()})


# --------------------------------------------------------------------------- training

def evaluate_candidate(name, estimator, grid, n_iter, X_train, y_train, X_test, y_test,
                       cv, target_recall, n_jobs, random_state) -> dict:
    """Tune one candidate, log it to MLflow (parent + one child per trial) and return its results."""
    start = time.time()
    with mlflow.start_run(run_name=name) as parent:
        mlflow.set_tags({"candidate": name, "role": "candidate", "selection_metric": SELECTION_METRIC})

        if grid:
            n_iter = min(n_iter, len(ParameterGrid(grid)))
            search = RandomizedSearchCV(estimator, grid, n_iter=n_iter, scoring=SCORING,
                                        refit=SELECTION_METRIC, cv=cv, n_jobs=n_jobs,
                                        random_state=random_state, error_score="raise")
            search.fit(X_train, y_train)
            res, best_i = search.cv_results_, search.best_index_
            for i, params in enumerate(res["params"]):
                with mlflow.start_run(run_name=f"{name}-trial-{i:02d}", nested=True):
                    mlflow.set_tags({"candidate": name, "role": "trial"})
                    mlflow.log_params(params)
                    mlflow.log_metrics({f"cv_{m}_{s}": float(res[f"{s}_test_{m}"][i])
                                        for m in SCORING for s in ("mean", "std")})
            best_params = search.best_params_
            model = search.best_estimator_
            cv_scores = {m: (float(res[f"mean_test_{m}"][best_i]), float(res[f"std_test_{m}"][best_i]))
                         for m in SCORING}
        else:  # baseline: nothing to tune
            res = cross_validate(estimator, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=n_jobs)
            best_params, n_iter = {}, 0
            model = estimator.fit(X_train, y_train)
            cv_scores = {m: (float(res[f"test_{m}"].mean()), float(res[f"test_{m}"].std())) for m in SCORING}

        # operating threshold from out-of-fold probabilities on the training split only
        oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=n_jobs)[:, 1]
        threshold = choose_threshold(y_train, oof, target_recall) if grid else 0.5

        proba = model.predict_proba(X_test)[:, 1]
        test_default = classification_metrics(y_test, proba, 0.5)
        test_tuned = classification_metrics(y_test, proba, threshold)
        fit_seconds = time.time() - start

        mlflow.log_params({**{f"best_{k}": v for k, v in best_params.items()},
                           "n_trials": n_iter, "cv_folds": cv.get_n_splits(),
                           "target_recall": target_recall})
        mlflow.log_metrics({f"cv_{m}_mean": s[0] for m, s in cv_scores.items()})
        mlflow.log_metrics({f"cv_{m}_std": s[1] for m, s in cv_scores.items()})
        mlflow.log_metrics({"threshold": threshold, "fit_seconds": fit_seconds})
        _log_prefixed("test_", test_default)
        _log_prefixed("test_thr_", test_tuned)

    return {"name": name, "model": model, "params": best_params, "n_trials": n_iter,
            "cv": cv_scores, "threshold": threshold, "test_default": test_default,
            "test_tuned": test_tuned, "run_id": parent.info.run_id, "fit_seconds": fit_seconds}


def comparison_table(results: list[dict]) -> pd.DataFrame:
    """One row per candidate, sorted by the selection metric."""
    rows = []
    for r in results:
        rows.append({
            "model": r["name"],
            "cv_roc_auc": r["cv"]["roc_auc"][0], "cv_roc_auc_std": r["cv"]["roc_auc"][1],
            "cv_pr_auc": r["cv"]["average_precision"][0],
            "cv_f1": r["cv"]["f1"][0],
            "test_roc_auc": r["test_default"]["roc_auc"], "test_pr_auc": r["test_default"]["pr_auc"],
            "test_accuracy": r["test_default"]["accuracy"], "test_f1": r["test_default"]["f1"],
            "test_recall": r["test_default"]["recall"], "test_precision": r["test_default"]["precision"],
            "threshold": r["threshold"],
            "thr_recall": r["test_tuned"]["recall"], "thr_precision": r["test_tuned"]["precision"],
            "thr_f1": r["test_tuned"]["f1"], "thr_fp": r["test_tuned"]["fp"], "thr_fn": r["test_tuned"]["fn"],
            "n_trials": r["n_trials"], "fit_seconds": r["fit_seconds"],
        })
    return (pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False, kind="stable")
            .reset_index(drop=True))


def save_best(best: dict, table: pd.DataFrame, models_dir: Path, n_train: int, n_test: int,
              target_recall: float) -> dict:
    """Write the fitted model, its metadata and the comparison table."""
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["model"], models_dir / MODEL_FILE)
    # XGBoost pickles are not portable across platforms; its own UBJSON format is.
    portable = models_dir / PORTABLE_XGB_FILE
    if isinstance(best["model"], XGBClassifier):
        best["model"].save_model(portable)
    else:
        portable.unlink(missing_ok=True)
    table.to_csv(models_dir / "model_comparison.csv", index=False, float_format="%.6f")
    metadata = {
        "model_name": best["name"],
        "estimator": type(best["model"]).__name__,
        "params": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                   for k, v in best["params"].items()},
        "model_file": MODEL_FILE,
        "portable_model_file": PORTABLE_XGB_FILE if portable.is_file() else None,
        "features": FEATURES,
        "target": TARGET,
        "positive_class": 1,
        "positive_label": "faulty",
        "threshold": round(best["threshold"], 6),
        "target_recall": target_recall,
        "selection_metric": f"cv_{SELECTION_METRIC}",
        "cv_folds": CV_FOLDS,
        "cv": {m: {"mean": round(s[0], 6), "std": round(s[1], 6)} for m, s in best["cv"].items()},
        "test_at_0.5": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in best["test_default"].items()},
        "test_at_threshold": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in best["test_tuned"].items()},
        "n_train": n_train, "n_test": n_test,
        "dataset_sha256_lf_normalised": dataset_hash(),
        "git_commit": git_commit(),
        "mlflow_run_id": best["run_id"],
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__, "joblib": joblib.__version__},
    }
    (models_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def load_saved_model(models_dir: Path = DEFAULT_MODELS_DIR):
    """Load the saved best model: the portable XGBoost file when the metadata names one, else the pickle."""
    metadata = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    if metadata.get("portable_model_file"):
        model = XGBClassifier()
        model.load_model(models_dir / metadata["portable_model_file"])
        return model
    return joblib.load(models_dir / metadata.get("model_file", MODEL_FILE))


def train(data_dir: Path = DEFAULT_DATA_DIR, models_dir: Path | None = DEFAULT_MODELS_DIR,
          mlruns_dir: Path = DEFAULT_MLRUNS_DIR, tracking_uri: str | None = None,
          only: list[str] | None = None, quick: bool = False, target_recall: float = TARGET_RECALL,
          n_jobs: int = -1, random_state: int = RANDOM_STATE, verbose: bool = True):
    """Run the whole experiment. Returns (comparison table, best result, metadata or None)."""
    X_train, y_train, X_test, y_test = load_splits(data_dir)
    setup_mlflow(mlruns_dir, tracking_uri)
    cv = StratifiedKFold(3 if quick else CV_FOLDS, shuffle=True, random_state=random_state)

    pool = {BASELINE: (DummyClassifier(strategy="most_frequent"), {}, 0), **candidates(random_state)}
    if only:
        unknown = sorted(set(only) - set(pool))
        if unknown:
            raise ValueError(f"unknown model(s): {unknown}; choose from {sorted(pool)}")
        pool = {k: v for k, v in pool.items() if k == BASELINE or k in only}

    results = []
    for name, (est, grid, n_iter) in pool.items():
        r = evaluate_candidate(name, est, grid, 2 if quick else n_iter, X_train, y_train,
                               X_test, y_test, cv, target_recall, n_jobs, random_state)
        results.append(r)
        if verbose:
            print(f"  {name:<18} cv ROC-AUC {r['cv']['roc_auc'][0]:.4f} ± {r['cv']['roc_auc'][1]:.4f}"
                  f"  test ROC-AUC {r['test_default']['roc_auc']:.4f}  ({r['fit_seconds']:.0f}s)", flush=True)

    table = comparison_table(results)
    tuned = [r for r in results if r["name"] != BASELINE]
    if not tuned:
        raise ValueError("no candidate models selected")
    best = max(tuned, key=lambda r: r["cv"][SELECTION_METRIC][0])

    metadata = None
    if models_dir is not None:
        metadata = save_best(best, table, models_dir, len(X_train), len(X_test), target_recall)
        with mlflow.start_run(run_id=best["run_id"]):
            mlflow.set_tag("best_model", "true")
            for f in (MODEL_FILE, PORTABLE_XGB_FILE, "model_metadata.json", "model_comparison.csv"):
                if (models_dir / f).is_file():
                    mlflow.log_artifact(str(models_dir / f))
    return table, best, metadata


# --------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="folder with train.csv and test.csv")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="where to save the best model")
    parser.add_argument("--mlruns-dir", type=Path, default=DEFAULT_MLRUNS_DIR, help="local MLflow store")
    parser.add_argument("--tracking-uri", default=None, help="MLflow tracking URI (overrides --mlruns-dir)")
    parser.add_argument("--models", nargs="+", default=None, metavar="NAME",
                        help=f"subset of candidates ({', '.join(candidates())}); the baseline always runs")
    parser.add_argument("--target-recall", type=float, default=TARGET_RECALL, help="recall the threshold must keep (default 0.90)")
    parser.add_argument("--quick", action="store_true", help="2 draws per model and 3 folds (smoke test)")
    parser.add_argument("--n-jobs", type=int, default=-1, help="parallel CV fits (default: all cores)")
    parser.add_argument("--no-save", action="store_true", help="do not write models/")
    args = parser.parse_args(argv)

    if not 0 < args.target_recall <= 1:
        print("ERROR: --target-recall must be in (0, 1]", file=sys.stderr)
        return 1

    line = "=" * 72
    print(line)
    print("MODEL TRAINING")
    print(line)
    print(f"Selection: cv {SELECTION_METRIC}; threshold for recall >= {args.target_recall:.2f}"
          f"{'; QUICK MODE' if args.quick else ''}")
    try:
        table, best, metadata = train(args.data_dir, None if args.no_save else args.models_dir,
                                      args.mlruns_dir, args.tracking_uri, args.models, args.quick,
                                      args.target_recall, args.n_jobs)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    cols = ["model", "cv_roc_auc", "test_roc_auc", "test_pr_auc", "test_f1",
            "threshold", "thr_recall", "thr_precision", "thr_fp", "thr_fn"]
    print("\nComparison (sorted by cv ROC-AUC; thr_* = test metrics at the tuned threshold):")
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 140):
        print(table[cols].to_string(index=False))

    t = best["test_tuned"]
    print(f"\nBest model      : {best['name']}  (params {best['params']})")
    print(f"Threshold       : {best['threshold']:.4f}  (recall target {args.target_recall:.2f}, set on training folds)")
    print(f"Test at thresh. : recall {t['recall']:.3f}, precision {t['precision']:.3f}, "
          f"FN {t['fn']}, FP {t['fp']}, TP {t['tp']}, TN {t['tn']}")
    if metadata is not None:
        print(f"Saved           : {args.models_dir / 'best_model.joblib'}")
        print(f"MLflow run      : {best['run_id']}  (experiment '{EXPERIMENT}')")
    return 0


if __name__ == "__main__":
    sys.exit(main())
