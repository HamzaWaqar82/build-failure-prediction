"""Tests for the inference script, using temporary input and output folders."""
import shutil

import pandas as pd
import pytest

import inference

RISKY = {"build_id": "r1", "changed_files": 48, "build_duration": 1100,
         "previous_test_failures": 9, "dependency_changes": 1, "previous_build_errors": 5}
SAFE = {"build_id": "s1", "changed_files": 2, "build_duration": 90,
        "previous_test_failures": 0, "dependency_changes": 0, "previous_build_errors": 0}


@pytest.fixture
def client(tmp_path, monkeypatch):
    for name in ("TEST_DATA", "PREDICTIONS", "REQUEST_LOG", "ALERTS"):
        monkeypatch.setattr(inference, name, tmp_path / getattr(inference, name).name)
    shutil.copy("data/cicd_build_test_data.csv", inference.TEST_DATA)
    inference.load_model()
    inference.predict_test_data()
    return inference.app.test_client()


def test_every_test_build_gets_a_prediction(client):
    result = pd.read_csv(inference.PREDICTIONS)
    assert len(result) == 100
    assert set(result["prediction"]) == {"failure", "success"}
    assert "build_status" not in result


def test_build_status_does_not_change_the_result(client):
    data = pd.read_csv(inference.TEST_DATA)
    flipped = data.assign(build_status=1 - data["build_status"])
    assert inference.predict(data).equals(inference.predict(flipped))


def test_risky_build_raises_an_alert_and_is_logged(client):
    assert client.post("/predict", json=RISKY).json["prediction"] == "failure"
    assert pd.read_csv(inference.ALERTS)["build_id"].tolist() == ["r1"]
    assert pd.read_csv(inference.REQUEST_LOG)["build_id"].tolist() == ["r1"]


def test_safe_build_raises_no_alert(client):
    assert client.post("/predict", json=SAFE).json["prediction"] == "success"
    assert not inference.ALERTS.exists()


@pytest.mark.parametrize("wrong", [None, [], {}, {**SAFE, "build_duration": "long"},
                                   {**SAFE, "changed_files": -1}])
def test_wrong_input_is_refused(client, wrong):
    assert client.post("/predict", json=wrong).status_code == 400


def test_home_page(client):
    assert b"100 builds checked" in client.get("/").data
