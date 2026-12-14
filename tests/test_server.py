from fastapi.testclient import TestClient

from horizon.server import create_app

client = TestClient(create_app())


def test_meta():
    r = client.get("/api/meta")
    assert r.status_code == 200
    assert r.json()["name"] == "Horizon"


def test_decomposition_demo_endpoint():
    r = client.get("/api/decomposition/demo")
    assert r.status_code == 200
    assert "trend" in r.json()


def test_decomposition_endpoint():
    series = [float(i % 12) for i in range(36)]
    r = client.post("/api/decomposition", json={"series": series, "period": 12})
    assert r.status_code == 200


def test_decomposition_endpoint_rejects_short_series():
    r = client.post("/api/decomposition", json={"series": [1.0, 2.0], "period": 12})
    assert r.status_code == 400


def test_ar_recovery_demo_endpoint():
    r = client.get("/api/ar-recovery/demo")
    assert r.status_code == 200
    assert abs(r.json()["recovered_phi"] - r.json()["true_phi"]) < 0.05


def test_forecasters_demo_endpoint():
    r = client.get("/api/forecasters/demo")
    assert r.status_code == 200
    assert "holt_winters" in r.json()["results"]


def test_leakage_demo_endpoint():
    r = client.get("/api/leakage/demo")
    assert r.status_code == 200
    assert len(r.json()["sweep"]) == 5


def test_anomaly_demo_endpoint():
    r = client.get("/api/anomaly/demo")
    assert r.status_code == 200
    assert r.json()["cusum_first_alarm_index"] is not None


def test_anomaly_detect_endpoint():
    residuals = [0.1, -0.1, 0.2, -0.2, 0.1, 15.0, 0.1, -0.1]
    r = client.post("/api/anomaly/detect", json={"residuals": residuals})
    assert r.status_code == 200
    assert "zscore" in r.json() and "cusum" in r.json()


def test_anomaly_detect_endpoint_rejects_too_few_points():
    r = client.post("/api/anomaly/detect", json={"residuals": [1.0, 2.0]})
    assert r.status_code == 400
