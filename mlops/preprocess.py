"""Clean the raw no-show CSV, build features and write a stratified train/test split."""
import argparse
import glob
import os

import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES = [
    "gender", "neighbourhood", "appointment_weekday", "age", "lead_days",
    "scholarship", "hypertension", "diabetes", "alcoholism", "handicap", "sms_received",
]
LABEL = "no_show"
SEED = 42

# Kaggle column names, including the dataset's own spellings "Hipertension" and "Handcap"
RENAME = {
    "Gender": "gender",
    "ScheduledDay": "scheduled_day",
    "AppointmentDay": "appointment_day",
    "Age": "age",
    "Neighbourhood": "neighbourhood",
    "Scholarship": "scholarship",
    "Hipertension": "hypertension",
    "Diabetes": "diabetes",
    "Alcoholism": "alcoholism",
    "Handcap": "handicap",
    "SMS_received": "sms_received",
    "No-show": "no_show_raw",
}


def build_features(raw):
    """Return a frame with the FEATURES columns and the no_show label."""
    df = raw.rename(columns=RENAME)
    # Booking has a time of day and the appointment is at midnight, so compare dates only
    booked = pd.to_datetime(df["scheduled_day"], utc=True).dt.normalize()
    appointment = pd.to_datetime(df["appointment_day"], utc=True).dt.normalize()
    df["lead_days"] = (appointment - booked).dt.days
    df["appointment_weekday"] = appointment.dt.day_name()
    df[LABEL] = (df["no_show_raw"] == "Yes").astype(int)
    df = df[(df["lead_days"] >= 0) & (df["age"] >= 0)]
    return df[FEATURES + [LABEL]].reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="/opt/ml/processing/input")
    parser.add_argument("--output-dir", default="/opt/ml/processing")
    parser.add_argument("--sample-fraction", type=float, default=1.0)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.input_dir, "*.csv")))
    if not files:
        raise SystemExit(f"No CSV file found in {args.input_dir}")
    raw = pd.read_csv(files[0])
    df = build_features(raw)
    print(f"Read {len(raw)} rows from {files[0]}, kept {len(df)} after cleaning")

    if args.sample_fraction < 1.0:
        df = df.sample(frac=args.sample_fraction, random_state=SEED)

    train, test = train_test_split(df, test_size=0.2, stratify=df[LABEL], random_state=SEED)
    for name, part in (("train", train), ("test", test)):
        folder = os.path.join(args.output_dir, name)
        os.makedirs(folder, exist_ok=True)
        part.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
        print(f"{name}: {len(part)} rows, no-show rate {part[LABEL].mean():.3f}")


if __name__ == "__main__":
    main()
