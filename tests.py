"""Local tests: the gate rejects bad models, risk bands behave, PII is redacted and unsafe drafts are caught."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(ROOT, "mlops"), os.path.join(ROOT, "app")]

from evaluate import check_gate, compute_metrics  # noqa: E402
from services import Draft, check_draft, redact  # noqa: E402
from train import FEATURES, LABEL, build_model, choose_cuts, risk_band  # noqa: E402

# Fixed here rather than read from config.yaml, so raising the config threshold
# to demonstrate a cloud gate failure does not break these tests
MIN_AUC, MIN_RECALL = 0.65, 0.55


def random_rows(n, seed):
    """Rows with the 11 features and a label that has no link to them."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "gender": rng.choice(["F", "M"], n),
        "neighbourhood": rng.choice(["CENTRO", "JARDIM CAMBURI", "MARIA ORTIZ", "ITARARE"], n),
        "appointment_weekday": rng.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"], n),
        "age": rng.integers(0, 90, n),
        "lead_days": rng.integers(0, 60, n),
        "scholarship": rng.integers(0, 2, n),
        "hypertension": rng.integers(0, 2, n),
        "diabetes": rng.integers(0, 2, n),
        "alcoholism": rng.integers(0, 2, n),
        "handicap": rng.integers(0, 5, n),
        "sms_received": rng.integers(0, 2, n),
    })
    df[LABEL] = (rng.random(n) < 0.2).astype(int)
    return df[FEATURES + [LABEL]]


def test_model_trained_on_noise_is_rejected():
    train, val, test = random_rows(3000, 1), random_rows(1000, 2), random_rows(2000, 3)
    model = build_model().fit(train[FEATURES], train[LABEL])
    cut1, cut2 = choose_cuts(val[LABEL], model.predict_proba(val[FEATURES])[:, 1], 0.60, 0.15)
    metrics = compute_metrics({"model": model, "cut1": cut1, "cut2": cut2}, test)
    passed, reasons = check_gate(metrics, MIN_AUC, MIN_RECALL)
    assert not passed
    assert any("ROC-AUC" in r for r in reasons)


def test_weak_metrics_give_two_reasons():
    passed, reasons = check_gate({"roc_auc": 0.58, "recall": 0.40}, MIN_AUC, MIN_RECALL)
    assert not passed
    assert len(reasons) == 2


def test_regression_against_approved_model_is_rejected():
    passed, reasons = check_gate(
        {"roc_auc": 0.70, "recall": 0.60}, MIN_AUC, MIN_RECALL, baseline_auc=0.74, max_regression=0.02
    )
    assert not passed
    assert "approved" in reasons[0]


def test_good_model_passes():
    passed, reasons = check_gate({"roc_auc": 0.72, "recall": 0.61}, MIN_AUC, MIN_RECALL)
    assert passed
    assert reasons == []


def test_risk_band():
    assert risk_band(0.10, 0.20, 0.30) == "low"
    assert risk_band(0.25, 0.20, 0.30) == "medium"
    assert risk_band(0.30, 0.20, 0.30) == "high"


def test_choose_cuts_are_ordered():
    rng = np.random.default_rng(0)
    proba = rng.beta(2, 6, 2000)
    y = (rng.random(2000) < proba).astype(int)
    cut1, cut2 = choose_cuts(y, proba, 0.60, 0.15)
    assert 0 <= cut1 < cut2 <= 1
    # When the riskiest fraction is too large for cut 2 to sit above cut 1, it moves halfway to 1.0
    cut1, cut2 = choose_cuts(y, proba, 0.60, 0.90)
    assert 0 <= cut1 < cut2 <= 1


# --- App: PII redaction and draft validation (no AWS calls) ---

def test_pii_is_redacted():
    note = ("Nimal Silva asked us to call his wife on 077 123 4567. "
            "NIC 199012345678, email nimal.silva@example.com.")
    text, count = redact(note, "Nimal Silva", "0771234567")
    for detail in ("Nimal", "Silva", "077 123 4567", "199012345678", "nimal.silva@example.com"):
        assert detail not in text
    assert count >= 4


def test_medical_draft_is_rejected():
    draft = Draft(sms="Hello [PATIENT_NAME], please bring your diabetes results on Monday.")
    assert any("medical" in problem for problem in check_draft(draft, "medium"))


def test_high_band_without_call_script_has_one_problem():
    draft = Draft(sms="Hello [PATIENT_NAME], see you on Monday at 9:30. Reply YES to confirm.")
    assert check_draft(draft, "high") == ["high risk needs a call script"]


def test_clean_medium_draft_passes():
    draft = Draft(
        sms="Hello [PATIENT_NAME], a reminder of your appointment on Monday at 9:30. Reply YES to confirm.",
        reasons=["Booked far ahead"],
    )
    assert check_draft(draft, "medium") == []
