"""API tests against the real trained model. Skipped until `make train` has produced one."""
import pytest
from fastapi.testclient import TestClient

from f1predict.train import PROD

pytestmark = pytest.mark.skipif(not (PROD / "model.joblib").exists(), reason="no trained model yet")


@pytest.fixture(scope="module")
def client():
    from api.main import app
    return TestClient(app)


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_race_prediction_is_a_full_order(client):
    year = client.get("/api/seasons").json()[0]
    rnd = client.get(f"/api/seasons/{year}/races").json()[-1]["round"]
    res = client.get(f"/api/races/{year}/{rnd}/prediction").json()["results"]
    assert sorted(r["predicted_position"] for r in res) == list(range(1, len(res) + 1))
    assert sum(r["predicted_points"] for r in res) == 101


def test_custom_prediction_and_validation(client):
    drivers = client.get("/api/entry-list").json()["drivers"][:4]
    body = {"circuitId": "monza", "entries": [{"driverId": d["driverId"], "constructorId": d["constructorId"], "grid": i + 1}
                                              for i, d in enumerate(drivers)]}
    r = client.post("/api/predict", json=body)
    assert r.status_code == 200 and len(r.json()["results"]) == 4
    body["entries"][1]["grid"] = 1
    assert client.post("/api/predict", json=body).status_code == 422


def test_mlops_endpoints(client):
    assert client.get("/api/mlops/evaluation").json()["gate"]["passed"] in (True, False)
    assert isinstance(client.get("/api/mlops/runs").json(), list)


def test_dataset_upload_endpoint(client):
    sample = client.get("/api/sample-dataset")
    assert sample.status_code == 200 and sample.text.startswith("race,")
    r = client.post("/api/evaluate", content=sample.text, headers={"Content-Type": "text/csv"})
    assert r.status_code == 200 and r.json()["has_actual"]
    assert client.post("/api/evaluate", content="a,b\n1,2\n").status_code == 422


def test_upcoming_and_models_endpoints(client):
    up = client.get("/api/upcoming").json()
    assert up["races"] and len(up["projected_grid"]) >= 18
    rid = up["races"][0]["raceId"]
    res = client.post(f"/api/upcoming/{rid}/prediction", json={}).json()
    assert res["results"][0]["predicted_position"] == 1 and "retire_risk" in res["results"][0]
    assert client.post("/api/upcoming/1/prediction", json={}).status_code == 404
    m = client.get("/api/models").json()
    assert m["versions"][0]["status"] == "champion"
    assert client.post(f"/api/models/{m['versions'][0]['run_id']}/promote").status_code == 409
