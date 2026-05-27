from __future__ import annotations

import time

from fastapi.testclient import TestClient

import vision_template.web.app as web_app
from vision_template.checkpoints import load_checkpoint
from vision_template.config import TrainerConfig
from vision_template.trainer import Trainer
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


def slow_payload(tmp_path, run_name="api-slow"):
    payload = custom_payload(tmp_path, run_name=run_name)
    payload.update(
        {
            "epochs": 2,
            "batch_size": 4,
            "dataset": {
                "mode": "custom",
                "custom": {"dataloaders_factory": "tests.factories:create_slow_dataloaders"},
            },
            "scheduler": {"name": "step", "step_size": 1, "gamma": 0.1},
        }
    )
    return payload


def test_config_page_loads() -> None:
    client = TestClient(app)

    response = client.get("/")

    assert response.status_code == 200
    assert "Training Monitor" in response.text
    assert "Validation loss" in response.text
    assert "Global step / epoch" in response.text
    assert "Loss" in response.text
    assert '<select name="run_name" id="runSelect">' in response.text
    assert "Refresh runs" in response.text
    assert ">Start<" not in response.text
    assert ">Stop<" not in response.text


def test_config_page_preserves_runtime_inputs_while_editing() -> None:
    client = TestClient(app)

    response = client.get("/")

    assert response.status_code == 200
    assert "async function refresh({ updateRuntimeFields = false } = {})" in response.text
    assert "async function refreshRuns({ preserveSelection = true } = {})" in response.text
    assert "setInterval(refresh, 1000);" in response.text
    assert "refreshRuns().then(() => refresh({ updateRuntimeFields: true }));" in response.text
    assert "if (updateRuntimeFields) syncRuntimeFields(status);" in response.text


def test_runs_endpoint_returns_checkpoint_subdirectories(tmp_path) -> None:
    client = TestClient(app)
    (tmp_path / "zeta").mkdir()
    (tmp_path / "alpha").mkdir()
    (tmp_path / "_torch_hub").mkdir()
    (tmp_path / "not-a-run.txt").write_text("ignored", encoding="utf-8")

    response = client.get("/api/runs", params={"checkpoint_dir": str(tmp_path)})

    assert response.status_code == 200
    assert response.json() == {
        "checkpoint_dir": str(tmp_path),
        "runs": ["alpha", "zeta"],
    }


def test_runs_endpoint_returns_empty_list_for_missing_checkpoint_dir(tmp_path) -> None:
    client = TestClient(app)

    response = client.get("/api/runs", params={"checkpoint_dir": str(tmp_path / "missing")})

    assert response.status_code == 200
    assert response.json()["runs"] == []


def test_status_rejects_invalid_run_name() -> None:
    client = TestClient(app)

    response = client.get("/api/status", params={"run_name": "../bad"})

    assert response.status_code == 422


def test_metrics_endpoint_returns_losses_from_run_artifacts(tmp_path) -> None:
    client = TestClient(app)
    Trainer(TrainerConfig(**custom_payload(tmp_path))).run()

    status = client.get(
        "/api/status",
        params={"run_name": "api-tiny", "checkpoint_dir": str(tmp_path)},
    ).json()

    assert status["status"] == "completed"
    metrics = client.get(
        "/api/metrics",
        params={"run_name": "api-tiny", "checkpoint_dir": str(tmp_path)},
    ).json()
    assert any(metric["type"] == "train" for metric in metrics)
    assert any(metric["type"] == "val" for metric in metrics)
    assert any(metric["type"] == "train_step" for metric in metrics)


def test_hyperparameter_update_writes_controls_file(tmp_path) -> None:
    client = TestClient(app)

    response = client.post(
        "/api/hyperparameters",
        params={"run_name": "api-tiny", "checkpoint_dir": str(tmp_path)},
        json={"learning_rate": 0.01, "weight_decay": 0.2},
    )

    assert response.status_code == 200
    assert response.json()["learning_rate"] == 0.01
    assert response.json()["weight_decay"] == 0.2
    assert (tmp_path / "api-tiny" / "controls.json").exists()


def test_web_lr_update_keeps_active_scheduler_in_sync(tmp_path) -> None:
    client = TestClient(app)
    config = TrainerConfig(**slow_payload(tmp_path))
    try:
        web_app.service.start(config)
        assert web_app.service.wait_for_metric(timeout=5) is not None

        response = client.post(
            "/api/hyperparameters",
            params={"run_name": "api-slow", "checkpoint_dir": str(tmp_path)},
            json={"learning_rate": 0.02},
        )

        assert response.status_code == 200
        assert response.json()["learning_rate"] == 0.02
        status = _wait_for_service_status({"completed", "failed"})
        assert status.status == "completed"
        checkpoint = load_checkpoint(tmp_path / "api-slow" / "latest.pt", map_location="cpu")
        param_group = checkpoint["optimizer"]["param_groups"][0]
        status_response = client.get(
            "/api/status",
            params={"run_name": "api-slow", "checkpoint_dir": str(tmp_path)},
        )

        assert param_group["lr"] == 0.0002
        assert checkpoint["scheduler"]["base_lrs"] == [0.02]
        assert status_response.json()["learning_rate"] == 0.0002
    finally:
        if web_app.service.status().status not in {"completed", "failed", "stopped", "idle"}:
            web_app.service.stop()
            _wait_for_service_status({"stopped", "completed", "failed"})


def _wait_for_service_status(statuses: set[str]):
    status = web_app.service.status()
    for _ in range(100):
        status = web_app.service.status()
        if status.status in statuses:
            break
        time.sleep(0.05)
    return status
