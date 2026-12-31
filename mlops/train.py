"""Train the no-show model, choose the risk band cut-offs, and serve predictions on the endpoint."""
import argparse
import glob
import json
import os
import tarfile

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Binarizer, FunctionTransformer, OneHotEncoder, StandardScaler

CATEGORICAL = ["gender", "neighbourhood", "appointment_weekday"]
NUMERIC = [
    "age", "lead_days", "scholarship", "hypertension",
    "diabetes", "alcoholism", "handicap", "sms_received",
]
FEATURES = CATEGORICAL + NUMERIC
LABEL = "no_show"
SEED = 42


def build_model():
    """Return an untrained pipeline: encoding and scaling, then logistic regression."""
    # Same-day appointments are rarely missed (about 5% against 23-33% for any later day),
    # a step a straight-line lead_days term cannot capture. Built-in transformers only, so the
    # saved model loads in any process (a function defined here would be pickled as __main__).
    columns = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numeric", StandardScaler(), NUMERIC),
        ("booked_ahead", Binarizer(threshold=0), ["lead_days"]),  # 0 = same day, 1 = booked ahead
        ("log_lead_days", Pipeline([
            ("log", FunctionTransformer(np.log1p)),
            ("scale", StandardScaler()),
        ]), ["lead_days"]),
    ])
    # No class weights, so the predicted probabilities stay close to the real no-show rate
    return Pipeline([("columns", columns), ("model", LogisticRegression(max_iter=1000))])


def choose_cuts(y, proba, target_recall, high_risk_fraction):
    """Return (cut1, cut2): the low/medium and medium/high probability thresholds."""
    _, recall, thresholds = precision_recall_curve(y, proba)
    # recall[i] is the recall at thresholds[i]; recall falls as the threshold rises
    reaches_target = np.where(recall[:-1] >= target_recall)[0]
    cut1 = float(thresholds[reaches_target.max()]) if len(reaches_target) else float(thresholds[0])
    cut2 = float(np.quantile(proba, 1 - high_risk_fraction))
    if cut2 <= cut1:
        cut2 = (cut1 + 1.0) / 2
    return cut1, cut2


def risk_band(p, cut1, cut2):
    """Map a no-show probability to low, medium or high."""
    if p >= cut2:
        return "high"
    if p >= cut1:
        return "medium"
    return "low"


# The SageMaker scikit-learn container finds the three functions below by name.

def model_fn(model_dir):
    """Load the saved bundle {model, cut1, cut2}."""
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(request_body, content_type):
    """Accept one JSON record or a list of records and return a DataFrame of FEATURES."""
    if content_type != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}")
    if isinstance(request_body, bytes):
        request_body = request_body.decode("utf-8")
    data = json.loads(request_body)
    records = data if isinstance(data, list) else [data]
    return pd.DataFrame(records, columns=FEATURES)


def predict_fn(input_data, bundle):
    """Return {probability, label, band, cut1, cut2} for each record, as plain Python types."""
    cut1, cut2 = bundle["cut1"], bundle["cut2"]
    probabilities = bundle["model"].predict_proba(input_data)[:, 1]
    return [
        {
            "probability": round(float(p), 4),
            "label": int(p >= cut1),
            "band": risk_band(p, cut1, cut2),
            "cut1": round(cut1, 4),
            "cut2": round(cut2, 4),
        }
        for p in probabilities
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-recall", type=float, default=0.60)
    parser.add_argument("--high-risk-fraction", type=float, default=0.15)
    parser.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    # A training job packs model-dir into model.tar.gz itself; a processing job needs us to do it
    parser.add_argument("--archive-dir", default=None)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.train, "*.csv")))
    if not files:
        raise SystemExit(f"No CSV file found in {args.train}")
    df = pd.read_csv(files[0])

    fit_df, val_df = train_test_split(df, test_size=0.2, stratify=df[LABEL], random_state=SEED)
    model = build_model()
    model.fit(fit_df[FEATURES], fit_df[LABEL])

    val_proba = model.predict_proba(val_df[FEATURES])[:, 1]
    cut1, cut2 = choose_cuts(val_df[LABEL], val_proba, args.target_recall, args.high_risk_fraction)
    print(f"Trained on {len(fit_df)} rows, validation ROC-AUC {roc_auc_score(val_df[LABEL], val_proba):.3f}")
    print(f"cut1 {cut1:.4f}, cut2 {cut2:.4f}")

    os.makedirs(args.model_dir, exist_ok=True)
    model_path = os.path.join(args.model_dir, "model.joblib")
    joblib.dump({"model": model, "cut1": cut1, "cut2": cut2}, model_path)

    if args.archive_dir:
        os.makedirs(args.archive_dir, exist_ok=True)
        with tarfile.open(os.path.join(args.archive_dir, "model.tar.gz"), "w:gz") as tar:
            tar.add(model_path, arcname="model.joblib")


if __name__ == "__main__":
    main()
