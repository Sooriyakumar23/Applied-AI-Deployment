"""AWS logic for the front-desk app: MFA sign-in, no-show prediction and its safe fallback."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

AWS_PROFILE = os.getenv("AWS_PROFILE", "noshow-staff")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
APP_ROLE_ARN = os.getenv("APP_ROLE_ARN", "")
MFA_DEVICE_ARN = os.getenv("MFA_DEVICE_ARN", "")
ENDPOINT_NAME = os.getenv("ENDPOINT_NAME", "noshow-endpoint")
GUARDRAIL_ID = os.getenv("GUARDRAIL_ID", "")
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0")
# STS allows 15 minutes at least, and the app role allows 60 at most
SESSION_MINUTES = min(max(int(os.getenv("SESSION_MINUTES", "30")), 15), 60)

# Fail fast instead of hanging the screen: 5 s to connect, 60 s to answer, at most 2 retries
AWS_CONFIG = Config(connect_timeout=5, read_timeout=60, retries={"total_max_attempts": 3, "mode": "standard"})

ACTIONS = {
    "low": "No contact needed.",
    "medium": "Send a confirmation SMS.",
    "high": "Call the patient 2 days before and offer to reschedule.",
}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def start_session(mfa_code):
    """Exchange the staff user's MFA code for temporary app-role credentials."""
    code = str(mfa_code).strip()
    if not (len(code) == 6 and code.isdigit()):
        raise ValueError("The MFA code must be 6 digits.")
    sts = boto3.Session(profile_name=AWS_PROFILE, region_name=AWS_REGION).client("sts", config=AWS_CONFIG)
    response = sts.assume_role(
        RoleArn=APP_ROLE_ARN,
        RoleSessionName="noshow-front-desk",
        SerialNumber=MFA_DEVICE_ARN,
        TokenCode=code,
        DurationSeconds=SESSION_MINUTES * 60,
    )
    return response["Credentials"]


def session_valid(creds):
    """True while the temporary credentials have not expired."""
    return bool(creds) and datetime.now(timezone.utc) < creds["Expiration"]


def _aws(creds):
    """A boto3 session that signs every call with the temporary credentials."""
    return boto3.Session(
        aws_access_key_id=creds["AccessKeyId"],
        aws_secret_access_key=creds["SecretAccessKey"],
        aws_session_token=creds["SessionToken"],
        region_name=AWS_REGION,
    )


def _day(value):
    return value.date() if isinstance(value, datetime) else value


def build_features(form):
    """Turn the form into the model's 11 features, using the same date rule as preprocessing."""
    booked, appointment = _day(form["booked"]), _day(form["appointment"])
    return {
        "gender": form["gender"],
        "neighbourhood": form["neighbourhood"],
        "appointment_weekday": WEEKDAYS[appointment.weekday()],
        "age": int(form["age"]),
        "lead_days": (appointment - booked).days,
        "scholarship": int(bool(form["scholarship"])),
        "hypertension": int(bool(form["hypertension"])),
        "diabetes": int(bool(form["diabetes"])),
        "alcoholism": int(bool(form["alcoholism"])),
        "handicap": int(form["handicap"]),
        "sms_received": int(bool(form["sms_received"])),
    }


def _fallback(features, error):
    """A labelled rule-of-thumb estimate for when the endpoint cannot answer."""
    band = "high" if features["lead_days"] > 14 else "medium"
    return {
        "probability": None, "band": band, "action": ACTIONS[band],
        "version": None, "source": "fallback", "error": error,
    }


def predict(creds, features):
    """Score one appointment on the endpoint; on any AWS error return the fallback instead."""
    try:
        session = _aws(creds)
        response = session.client("sagemaker-runtime", config=AWS_CONFIG).invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(features),
        )
        result = json.loads(response["Body"].read())[0]
        # The endpoint config is named noshow-config-v<N>, which tells us the live model version
        config_name = session.client("sagemaker", config=AWS_CONFIG).describe_endpoint(
            EndpointName=ENDPOINT_NAME
        )["EndpointConfigName"]
        version = config_name.rsplit("-v", 1)[-1] if "-v" in config_name else config_name
    except (BotoCoreError, ClientError, ValueError, KeyError, IndexError) as error:
        return _fallback(features, str(error))
    return {**result, "action": ACTIONS[result["band"]], "version": version, "source": "model"}


def risk_factors(features):
    """2 to 4 plain, non-medical reasons for the foundation model to mention."""
    factors = []
    lead = features["lead_days"]
    if lead > 14:
        factors.append(f"Booked {lead} days ahead, and far-ahead bookings are missed more often")
    if not features["sms_received"]:
        factors.append("No reminder SMS has been sent yet")
    age = features["age"]
    if 18 <= age <= 30:
        factors.append("Younger adults (18-30) miss appointments more often")
    elif age < 18:
        factors.append("Appointment for a child, so a parent or guardian needs to attend")
    weekday = features["appointment_weekday"]
    if weekday in ("Monday", "Saturday"):
        factors.append(f"Appointments on a {weekday} are missed more often")
    # Top up with neutral facts not already covered, so there are always at least two
    neutral = []
    if lead <= 14:
        neutral.append(f"Booked {lead} days ahead")
    if weekday not in ("Monday", "Saturday"):
        neutral.append(f"Appointment on a {weekday}")
    factors += neutral[:max(0, 2 - len(factors))]
    return factors[:4]
