from __future__ import annotations

import time

from fastapi.testclient import TestClient

from vision_template.web.app import app


def custom_payload(tmp_path, run_name="api-tiny"):
    return {
        "run_name": run_name,
        "checkpoint_dir": str(tmp_path),
        "device": "cpu",
        "epochs": 1,
        "batch_size": 2,
        "workers": 0,
        "dataset": {"mode": "custom", "custom": {"dataloaders_factory": "tests.factories:create_dataloaders"}},
        "model": {"factory": "tests.factories:create_model"},
        "loss": {"factory": "tests.factories:create_loss"},
        "optimizer": {"name": "sgd", "learning_rate": 0.05},
    }


def wait_for_finished(client: TestClient) -> dict:
    for _ in range(100):
        status = client.get("/api/status").json()
        if status["status"] in {"completed", "failed", "stopped"}:
            return status
        time.sleep(0.05)
    return client.get("/api/status").json()


def test_config_page_loads() -> None:
    client = TestClient(app)

    response = client.get("/")

    assert response.status_code == 200
    assert "PyTorch Trainer" in response.text


def test_start_rejects_invalid_config() -> None:
    client = TestClient(app)

    response = client.post(
        "/api/start",
        json={"run_name": "bad", "dataset": {"mode": "custom", "custom": {"dataloaders_factory": ""}}},
    )

    assert response.status_code == 422


def test_start_creates_run_and_metrics_endpoint_returns_losses(tmp_path) -> None:
    client = TestClient(app)

    response = client.post("/api/start", json=custom_payload(tmp_path))
    assert response.status_code == 200
    status = wait_for_finished(client)

    assert status["status"] == "completed"
    metrics = client.get("/api/metrics").json()
    assert any(metric["type"] == "train" for metric in metrics)
    assert any(metric["type"] == "val" for metric in metrics)


def test_stop_transitions_status() -> None:
    client = TestClient(app)

    response = client.post("/api/stop")

    assert response.status_code == 200
    assert response.json()["status"] in {"stopping", "stopped"}
