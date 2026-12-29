"""Front-desk screen: sign in with MFA, score an appointment and draft a safe reminder. AWS logic lives in services.py."""
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError

import services

DATA = Path(__file__).resolve().parent.parent / "mlops" / "data" / "noshow.csv"

st.set_page_config(page_title="No-show assistant", page_icon="📅")
st.title("No-show assistant")
st.caption("Predicts missed appointments and drafts safe reminders. Use fabricated patient details only.")


@st.cache_data
def neighbourhoods():
    """Neighbourhood names the model was trained on, or an empty list if the dataset is missing."""
    if not DATA.exists():
        return []
    return sorted(pd.read_csv(DATA, usecols=["Neighbourhood"])["Neighbourhood"].dropna().unique())


# --- 1. Sign in with MFA ---
if not services.session_valid(st.session_state.get("creds")):
    if st.session_state.pop("creds", None) or st.session_state.pop("expired", False):
        st.warning("Session expired. Please sign in again.")
    with st.form("sign_in"):
        code = st.text_input("6-digit code from your authenticator app", max_chars=6)
        submitted = st.form_submit_button("Sign in")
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

# --- 2. Sidebar: session details ---
with st.sidebar:
    expires = creds["Expiration"].astimezone().strftime("%H:%M")
    st.success(f"Signed in. Session expires at {expires}.")
    if st.button("Sign out"):
        st.session_state.pop("creds", None)
        st.rerun()

# --- 3. Appointment form ---
with st.form("appointment"):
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
    boxes = st.columns(5)
    scholarship = boxes[0].checkbox("Scholarship")
    hypertension = boxes[1].checkbox("Hypertension")
    diabetes = boxes[2].checkbox("Diabetes")
    alcoholism = boxes[3].checkbox("Alcoholism")
    sms_received = boxes[4].checkbox("SMS received")
    handicap = st.select_slider("Handicap level", options=[0, 1, 2, 3, 4], value=0)
    note = st.text_area("Additional notes", max_chars=500,
                        help="Sent to the AI only after names, phones, NICs and emails are removed.")
    submitted = st.form_submit_button("Check no-show risk")

if not submitted:
    st.stop()

# --- 4. Validate and predict ---
if not services.session_valid(creds):
    st.session_state.pop("creds", None)
    st.session_state["expired"] = True
    st.rerun()
if appointment_day < booked:
    st.error("The appointment date can't be before the booking date.")
    st.stop()

features = services.build_features({
    "gender": gender, "age": age, "neighbourhood": neighbourhood,
    "booked": booked, "appointment": appointment_day,
    "scholarship": scholarship, "hypertension": hypertension, "diabetes": diabetes,
    "alcoholism": alcoholism, "handicap": handicap, "sms_received": sms_received,
})
with st.spinner("Scoring the appointment..."):
    result = services.predict(creds, features)

# --- 5. Result ---
st.subheader("No-show risk")
band = result["band"]
if result["source"] == "model":
    cols = st.columns(3)
    cols[0].metric("Risk", f"{result['probability']:.0%}")
    cols[1].metric("Band", band.capitalize())
    cols[2].metric("Model version", f"v{result['version']}")
    st.caption(f"Medium from {result['cut1']:.0%}, high from {result['cut2']:.0%} "
               "(cut-offs chosen on validation data when the model was trained).")
else:
    st.warning(f"The prediction service is unavailable, so this is a rule-based estimate: "
               f"**{band}** risk (high when booked more than 14 days ahead).")
    with st.expander("Error details"):
        st.code(result["error"], language=None)

if band == "low":
    st.success("Low risk: no contact needed. The foundation model was not called.")
    st.stop()

# --- 6. Draft the reminder ---
when = datetime.combine(appointment_day, appointment_time).strftime("%a %d %b %Y, %H:%M")
factors = services.risk_factors(features)
with st.spinner("Drafting the reminder..."):
    draft = services.draft_message(creds, band, result["probability"], result["action"], when,
                                   factors, note, name, phone)

st.subheader("Suggested action")
st.info(result["action"])
st.write("**Reminder SMS**")
st.code(draft["sms"], language=None, wrap_lines=True)
if draft["call_script"]:
    st.write("**Call script**")
    st.code(draft["call_script"], language=None, wrap_lines=True)
if draft["reasons"]:
    st.write("**Why it's worded this way**")
    st.markdown("\n".join(f"- {reason}" for reason in draft["reasons"]))

status = (f"{'AI draft' if draft['source'] == 'ai' else 'Safe template'} · {draft['status']} · "
          f"{draft['redacted_count']} item(s) redacted · guardrail {'on' if draft['guardrail'] else 'off'}")
(st.success if draft["source"] == "ai" else st.warning)(status)

with st.expander("What was sent to the foundation model"):
    st.write(f"Band: {band} · Action: {result['action']} · Appointment: {when}")
    st.markdown("\n".join(f"- {factor}" for factor in factors))
    st.write("Staff note after redaction:")
    st.code(draft["redacted_note"] or "(no note)", language=None, wrap_lines=True)
