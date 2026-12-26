"""Score the trained model on the test set and decide whether it may be registered."""
import argparse
import glob
import json
import os
import tarfile

import joblib
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

LABEL = "no_show"


def compute_metrics(bundle, df):
    """Return ROC-AUC, precision/recall/F1 at cut 1 and the share of appointments above cut 2."""
    y = df[LABEL]
    # The pipeline picks its own feature columns by name, so passing every other column is safe
    proba = bundle["model"].predict_proba(df.drop(columns=[LABEL]))[:, 1]
    flagged = (proba >= bundle["cut1"]).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "recall": round(float(recall_score(y, flagged)), 4),
        "precision": round(float(precision_score(y, flagged, zero_division=0)), 4),
        "f1": round(float(f1_score(y, flagged)), 4),
        "high_risk_share": round(float((proba >= bundle["cut2"]).mean()), 4),
    }


def check_gate(metrics, min_auc, min_recall, baseline_auc=0.0, max_regression=0.02):
    """Return (passed, reasons); baseline_auc 0.0 means no approved model to compare with."""
    reasons = []
    if metrics["roc_auc"] < min_auc:
        reasons.append(f"ROC-AUC {metrics['roc_auc']:.3f} is below {min_auc:.3f}")
    if metrics["recall"] < min_recall:
        reasons.append(f"recall {metrics['recall']:.3f} is below {min_recall:.3f}")
    if baseline_auc > 0 and metrics["roc_auc"] < baseline_auc - max_regression:
        reasons.append(
            f"ROC-AUC {metrics['roc_auc']:.3f} is more than {max_regression:.3f} "
            f"below the approved model's {baseline_auc:.3f}"
        )
    return not reasons, reasons


def load_bundle(model_dir):
    """Load model.joblib, unpacking SageMaker's model.tar.gz first if it is there."""
    archive = os.path.join(model_dir, "model.tar.gz")
    if os.path.exists(archive):
        with tarfile.open(archive) as tar:
            # The "data" filter blocks unsafe paths; older Pythons in the container lack it
            if hasattr(tarfile, "data_filter"):
                tar.extractall(model_dir, filter="data")
            else:
                tar.extractall(model_dir)
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/opt/ml/processing/model")
    parser.add_argument("--test-dir", default="/opt/ml/processing/test")
    parser.add_argument("--output-dir", default="/opt/ml/processing/evaluation")
    parser.add_argument("--min-auc", type=float, default=0.65)
    parser.add_argument("--min-recall", type=float, default=0.55)
    parser.add_argument("--baseline-auc", type=float, default=0.0)
    parser.add_argument("--max-regression", type=float, default=0.02)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.test_dir, "*.csv")))
    if not files:
        raise SystemExit(f"No CSV file found in {args.test_dir}")
    bundle = load_bundle(args.model_dir)
    metrics = compute_metrics(bundle, pd.read_csv(files[0]))
    passed, reasons = check_gate(
        metrics, args.min_auc, args.min_recall, args.baseline_auc, args.max_regression
    )

    report = {
        "metrics": metrics,
        "cuts": {"cut1": round(bundle["cut1"], 4), "cut2": round(bundle["cut2"], 4)},
        "thresholds": {
            "min_roc_auc": args.min_auc,
            "min_recall": args.min_recall,
            "baseline_auc": args.baseline_auc,
            "max_regression": args.max_regression,
        },
        # 1/0, not true/false: the pipeline's condition step compares a number
        "gate": {"passed": int(passed), "reason": "; ".join(reasons) or "all checks passed"},
    }
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "evaluation.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
