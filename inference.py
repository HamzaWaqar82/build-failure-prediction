"""Predicts whether CI/CD builds will succeed or fail.

1. At start-up it reads /input/data/cicd_build_test_data.csv and writes the
   results to /output/predictions.csv.
2. It then answers requests, so new builds can be checked over the network.
"""
import csv
import os
import pickle
import signal
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request

FEATURES = [
    "changed_files",
    "build_duration",
    "previous_test_failures",
    "dependency_changes",
    "previous_build_errors",
]
INPUT = Path(os.environ.get("INPUT_DIR", "/input/data"))
OUTPUT = Path(os.environ.get("OUTPUT_DIR", "/output"))
TEST_DATA = INPUT / "cicd_build_test_data.csv"
PREDICTIONS = OUTPUT / "predictions.csv"
REQUEST_LOG = INPUT / "requests.csv"   # every build received over the network
ALERTS = OUTPUT / "alerts.csv"         # every build predicted to fail

app = Flask(__name__)
model = None


def load_model():
    global model
    with open(Path(__file__).with_name("model.pkl"), "rb") as file:
        model = pickle.load(file)


def predict(builds):
    """Return the builds with a prediction added. Only FEATURES reach the model,
    so build_status is never used even when the input contains it."""
    failure = model.predict_proba(builds[FEATURES])[:, 1]
    result = builds[["build_id"] + FEATURES].copy()
    result["failure_probability"] = failure.round(3)
    result["prediction"] = ["failure" if p >= 0.5 else "success" for p in failure]
    return result


def append(path, rows):
    """Add rows to a CSV file, with a header when the file is new."""
    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        if file.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)


def predict_test_data():
    result = predict(pd.read_csv(TEST_DATA))
    # Write to a second file first, so nobody reads a half-written result
    temporary = PREDICTIONS.with_suffix(f".{socket.gethostname()}")
    result.to_csv(temporary, index=False)
    temporary.replace(PREDICTIONS)
    failures = (result["prediction"] == "failure").sum()
    print(f"Read {len(result)} builds from {TEST_DATA}", flush=True)
    print(f"Predicted {failures} failures and {len(result) - failures} successes", flush=True)
    print(f"Saved {PREDICTIONS}", flush=True)


@app.get("/health")
def health():
    return jsonify(status="ok", pod=socket.gethostname())


@app.get("/")
def home():
    rows = pd.read_csv(PREDICTIONS)
    alerts = pd.read_csv(ALERTS).tail(5).to_dict("records") if ALERTS.exists() else []
    return render_template(
        "home.html", rows=rows.head(12).to_dict("records"), total=len(rows),
        failures=int((rows["prediction"] == "failure").sum()),
        alerts=alerts, pod=socket.gethostname(),
    )


@app.post("/predict")
def predict_request():
    """Check one build, sent as JSON."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send one build as JSON"), 400
    wrong = [f for f in FEATURES
             if type(data.get(f)) not in (int, float) or not 0 <= data[f] < 1e9]
    if wrong:
        return jsonify(error=f"Missing or wrong values: {', '.join(wrong)}"), 400

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    build = {"build_id": str(data.get("build_id", ""))[:50], **{f: data[f] for f in FEATURES}}
    append(REQUEST_LOG, [{"time": now, **build}])
    answer = predict(pd.DataFrame([build])).to_dict("records")[0]
    if answer["prediction"] == "failure":
        append(ALERTS, [{"time": now, "build_id": answer["build_id"],
                         "failure_probability": answer["failure_probability"]}])
    return jsonify(**answer, pod=socket.gethostname())


if __name__ == "__main__":
    from waitress import serve

    # Kubernetes sends SIGTERM to stop a pod: exit cleanly when it arrives
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    load_model()
    predict_test_data()
    print("Waiting for requests on port 5000", flush=True)
    serve(app, host="0.0.0.0", port=5000)
