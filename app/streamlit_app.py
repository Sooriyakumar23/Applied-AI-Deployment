"""Front-desk screen: sign in with MFA, score an appointment and draft a safe reminder. AWS logic lives in services.py."""
from datetime import date, datetime, time
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError

import services

DATA = Path(__file__).resolve().parent.parent / "mlops" / "data" / "noshow.csv"

st.set_page_config(page_title="No-show assistant", page_icon="📅", layout="wide")

# Desktop layout: white cards on a soft background, one blue accent; red only for high risk and failures
st.markdown("""
<style>
.block-container, [data-testid="stMainBlockContainer"] {max-width: 1360px; padding: 2.2rem 2.5rem 3rem;}
[data-testid="stAppDeployButton"], .stAppDeployButton {display: none;}
[data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] {background: #ffffff;}
[data-testid="stForm"] {padding: 1.6rem 1.8rem;}
.stButton button, [data-testid="stFormSubmitButton"] button {min-height: 3rem; font-size: 1.05rem; font-weight: 600;}
[data-testid="stCode"] code, [data-testid="stCode"] pre {font-family: inherit !important; font-size: 1.02rem !important;
    white-space: pre-wrap !important; line-height: 1.55;}
.brand {display: flex; align-items: center; gap: .9rem;}
.brand-mark {flex-shrink: 0; width: 2.8rem; height: 2.8rem; border-radius: .8rem; background: #2563eb; color: #fff;
    display: grid; place-items: center; font-size: 1.4rem;}
.brand h1 {font-size: 1.7rem; margin: 0; padding: 0; font-weight: 700; letter-spacing: -.01em;}
.brand p {margin: 0; color: #64748b; font-size: .95rem;}
.session {text-align: right; color: #64748b; font-size: .92rem; padding-top: .7rem;}
.section {font-size: 1.15rem; font-weight: 700; margin: 0 0 .8rem; color: #0f172a;}
.kpis {display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-bottom: 1rem;}
.kpi {background: #fff; border: 1px solid #dfe4ec; border-radius: .9rem; padding: 1.1rem 1.25rem;}
.kpi-label {color: #64748b; font-size: .85rem; text-transform: uppercase; letter-spacing: .05em; font-weight: 600;}
.kpi-value {font-size: 2.1rem; font-weight: 700; margin-top: .25rem; line-height: 1.2;}
.kpi-sub {color: #64748b; font-size: .88rem; margin-top: .2rem;}
.kpi.fail {border-color: #fca5a5; background: #fef2f2;}
.kpi.fail .kpi-value {color: #b91c1c; font-size: 1.35rem;}
.pill {display: inline-block; padding: .15rem .9rem; border-radius: 999px; font-size: 1.6rem; font-weight: 700;}
.pill.low {background: #dcfce7; color: #15803d;}
.pill.medium {background: #fef3c7; color: #b45309;}
.pill.high {background: #fee2e2; color: #b91c1c;}
.action {background: #eff6ff; border: 1px solid #bfdbfe; border-radius: .9rem; padding: 1rem 1.25rem; margin-bottom: 1rem;}
.action b {color: #1d4ed8; display: block; font-size: .85rem; text-transform: uppercase; letter-spacing: .05em;}
.action span {font-size: 1.2rem; font-weight: 600;}
.checks {list-style: none; padding: 0 !important; margin: 0 0 1rem !important;}
.checks li {display: flex; gap: .7rem; align-items: baseline; padding: .65rem 1rem; border-radius: .7rem;
    background: #fff; border: 1px solid #dfe4ec; margin: 0 0 .5rem !important;}
.checks li.fail {background: #fef2f2; border-color: #fca5a5; color: #991b1b; font-weight: 600;}
.checks .k {color: #64748b; min-width: 12.5rem;}
.checks li.fail .k {color: #b91c1c;}
.alert {background: #fef2f2; border: 1px solid #fca5a5; border-left: 6px solid #dc2626; color: #7f1d1d;
    border-radius: .8rem; padding: .9rem 1.2rem; margin-bottom: 1rem; font-size: 1.02rem;}
.empty {background: #fff; border: 1.5px dashed #cbd5e1; border-radius: .9rem; padding: 4rem 2rem; text-align: center; color: #64748b;}
.empty div {font-size: 2.6rem;}
</style>
""", unsafe_allow_html=True)

BAND_TEXT = {"low": "Low", "medium": "Medium", "high": "High"}
DRAFT_PROBLEM = {
    "AI draft blocked by safety guardrail":
        "The safety guardrail blocked the note (medical details or instructions to the AI).",
    "AI draft failed validation": "The AI draft failed the safety checks twice.",
    "AI service unavailable": "The AI service could not be reached.",
}


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def brand():
    html('<div class="brand"><div class="brand-mark">📅</div><div><h1>No-show assistant</h1>'
         '<p>Predicts missed appointments and drafts safe reminders. Use fabricated patient details only.</p>'
         '</div></div>')


@st.cache_data
def neighbourhoods():
    """Neighbourhood names the model was trained on, or an empty list if the dataset is missing."""
    if not DATA.exists():
        return []
    return sorted(pd.read_csv(DATA, usecols=["Neighbourhood"])["Neighbourhood"].dropna().unique())


# --- 1. Sign in with MFA ---
if not services.session_valid(st.session_state.get("creds")):
    _, centre, _ = st.columns([1, 1.1, 1])
    with centre:
        st.write("")
        brand()
        st.write("")
        if st.session_state.pop("creds", None) or st.session_state.pop("expired", False):
            st.warning("Session expired. Please sign in again.")
        with st.form("sign_in"):
            html('<div class="section">Staff sign-in</div>')
            code = st.text_input("6-digit code from your authenticator app", max_chars=6)
            submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
        if submitted:
            signed_in = False
            try:
                st.session_state["creds"] = services.start_session(code)
                signed_in = True
            except ValueError as error:
                st.error(str(error))
            except (BotoCoreError, ClientError) as error:
                st.error(f"Sign-in failed. Check the code and your AWS profile. ({error})")
            # st.rerun() works by raising an exception, so it must stay outside the try block
            if signed_in:
                st.rerun()
    st.stop()

creds = st.session_state["creds"]

# --- 2. Header with session details ---
head, session, signout = st.columns([6, 2.2, 1])
with head:
    brand()
expires = creds["Expiration"].astimezone().strftime("%H:%M")
session.markdown(f'<div class="session">🔒 Signed in with MFA<br>Session expires at <b>{expires}</b></div>',
                 unsafe_allow_html=True)
if signout.button("Sign out", use_container_width=True):
    st.session_state.pop("creds", None)
    st.rerun()
st.write("")

form_col, result_col = st.columns([5, 6], gap="large")

# --- 3. Appointment form ---
with form_col:
    with st.form("appointment"):
        html('<div class="section">Appointment</div>')
        left, right = st.columns(2)
        name = left.text_input("Patient name (fake)", value="Kamal Perera")
        phone = right.text_input("Phone (fake)", value="0771234567")
        gender = left.selectbox("Gender", ["F", "M"])
        age = right.number_input("Age", min_value=0, max_value=115, value=30)
        options = neighbourhoods()
        neighbourhood = (st.selectbox("Neighbourhood", options) if options
                         else st.text_input("Neighbourhood", value="JARDIM DA PENHA"))
        left, mid, right = st.columns(3)
        booked = left.date_input("Booked on", value=date.today())
        appointment_day = mid.date_input("Appointment date", value=date.today())
        appointment_time = right.time_input("Appointment time", value=time(9, 0))
        st.write("Patient details")
        boxes = st.columns(3)
        scholarship = boxes[0].checkbox("Scholarship")
        hypertension = boxes[1].checkbox("Hypertension")
        diabetes = boxes[2].checkbox("Diabetes")
        alcoholism = boxes[0].checkbox("Alcoholism")
        sms_received = boxes[1].checkbox("SMS received")
        handicap = st.select_slider("Handicap level", options=[0, 1, 2, 3, 4], value=0)
        note = st.text_area("Additional notes", max_chars=500,
                            help="Sent to the AI only after names, phones, NICs and emails are removed.")
        submitted = st.form_submit_button("Check no-show risk", type="primary", use_container_width=True)

with result_col:
    html('<div class="section">Result</div>')
    if not submitted:
        html('<div class="empty"><div>🗓️</div><p>Fill in the appointment and click '
             '<b>Check no-show risk</b>.<br>The risk, the action for staff and a reminder draft appear here.</p></div>')
        st.stop()

    # --- 4. Validate and predict ---
    if not services.session_valid(creds):
        st.session_state.pop("creds", None)
        st.session_state["expired"] = True
        st.rerun()
    if appointment_day < booked:
        html('<div class="alert">🚩 <b>Check the dates.</b> The appointment date can\'t be before the booking date.</div>')
        st.stop()

    features = services.build_features({
        "gender": gender, "age": age, "neighbourhood": neighbourhood,
        "booked": booked, "appointment": appointment_day,
        "scholarship": scholarship, "hypertension": hypertension, "diabetes": diabetes,
        "alcoholism": alcoholism, "handicap": handicap, "sms_received": sms_received,
    })
    with st.spinner("Scoring the appointment..."):
        result = services.predict(creds, features)

    # --- 5. Draft the reminder (medium and high risk only) ---
    band = result["band"]
    draft = None
    when = datetime.combine(appointment_day, appointment_time).strftime("%a %d %b %Y, %H:%M")
    factors = services.risk_factors(features)
    if band != "low":
        with st.spinner("Drafting the reminder..."):
            draft = services.draft_message(creds, band, result["probability"], result["action"], when,
                                           factors, note, name, phone)

    # --- 6. Summary: failures flagged in red ---
    model_ok = result["source"] == "model"
    draft_ok = draft is None or draft["source"] == "ai"
    if not model_ok:
        html('<div class="alert">🚩 <b>Prediction service unavailable.</b> The risk below is a rule-based '
             'estimate (high when booked more than 14 days ahead), not the model.</div>')
    if not draft_ok:
        problem = DRAFT_PROBLEM.get(draft["status"], draft["status"])
        html(f'<div class="alert">🚩 <b>No reminder drafted.</b> {escape(problem)}</div>')

    if model_ok:
        risk = (f'<div class="kpi"><div class="kpi-label">No-show risk</div>'
                f'<div class="kpi-value">{result["probability"]:.0%}</div>'
                f'<div class="kpi-sub">Medium ≥ {result["cut1"]:.0%} · High ≥ {result["cut2"]:.0%}</div></div>')
        source = (f'<div class="kpi"><div class="kpi-label">Prediction from</div>'
                  f'<div class="kpi-value">v{result["version"]}</div><div class="kpi-sub">✅ Deployed model</div></div>')
    else:
        risk = ('<div class="kpi fail"><div class="kpi-label">No-show risk</div>'
                '<div class="kpi-value">🚩 N/A</div><div class="kpi-sub">Model unavailable</div></div>')
        source = ('<div class="kpi fail"><div class="kpi-label">Prediction from</div>'
                  '<div class="kpi-value">🚩 Rules</div><div class="kpi-sub">Rule-based estimate</div></div>')
    band_card = (f'<div class="kpi"><div class="kpi-label">Risk band</div>'
                 f'<div class="kpi-value"><span class="pill {band}">{BAND_TEXT[band]}</span></div></div>')
    html(f'<div class="kpis">{risk}{band_card}{source}</div>')
    if draft_ok:  # hidden when the AI draft hit a safety problem; the red banner explains it
        html(f'<div class="action"><b>What to do</b><span>{escape(result["action"])}</span></div>')

    checks = []
    if draft is None:
        checks.append(("ok", "Reminder", "Not needed: low risk, so the AI was not called"))
    else:
        checks.append(("ok", "Reminder", f"✅ {draft['status']}") if draft_ok
                      else ("fail", "Reminder", f"🚩 {draft['status']}"))
        checks.append(("ok", "Personal details removed", f"{draft['redacted_count']} item(s) before calling the AI"))
    html('<ul class="checks">' + "".join(
        f'<li class="{tone}"><span class="k">{label}</span><span>{escape(text)}</span></li>'
        for tone, label, text in checks) + "</ul>")
    if not model_ok:
        with st.expander("Error details"):
            st.code(result["error"], language=None)

    if draft is None or not draft_ok:  # only a validated AI draft is shown to staff
        st.stop()

    # --- 7. The reminder ---
    with st.container(border=True):
        st.markdown("**Reminder SMS**")
        st.code(draft["sms"], language=None, wrap_lines=True)
        if draft["call_script"]:
            st.markdown("**Call script**")
            st.code(draft["call_script"], language=None, wrap_lines=True)
        if draft["reasons"]:
            st.markdown("**Why it's worded this way**")
            st.markdown("\n".join(f"- {reason}" for reason in draft["reasons"]))
