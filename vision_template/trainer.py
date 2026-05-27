from __future__ import annotations

import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vision_template.checkpoints import (
    append_metric,
    load_checkpoint,
    read_metrics,
    read_json,
    restore_rng_state,
    save_checkpoint,
    save_resolved_config,
    write_json,
)
from vision_template.components import (
    build_dataloaders,
    build_loss,
    build_model,
    build_optimizer,
    build_scheduler,
    resolve_device,
    seed_everything,
)
from vision_template.config import RuntimeHyperparameters, StatusSnapshot, TrainerConfig


@dataclass(slots=True)
class TrainResult:
    epoch: int
    global_step: int
    best_metric: float | None


class Trainer:
    def __init__(self, config: TrainerConfig) -> None:
        self.config = config
        self.run_dir = config.run_dir
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.latest_path = self.run_dir / "latest.pt"
        self.best_path = self.run_dir / "best.pt"
        self.controls_path = self.run_dir / "controls.json"
        self.status_path = self.run_dir / "status.json"
        self.pause_event = threading.Event()
        self.stop_event = threading.Event()
        self.pause_event.set()
        self._optimizer: Any = None
        self._scheduler: Any = None
        self._optimizer_lock = threading.Lock()
        self._controls_mtime: float | None = None

    def pause(self) -> None:
        self.pause_event.clear()

    def resume(self) -> None:
        self.pause_event.set()

    def stop(self) -> None:
        self.stop_event.set()
        self.pause_event.set()

    def update_hyperparameters(
        self,
        *,
        learning_rate: float | None = None,
        weight_decay: float | None = None,
        momentum: float | None = None,
    ) -> dict[str, float | None]:
        if self._optimizer is None:
            return self.current_hyperparameters()
        with self._optimizer_lock:
            for group in self._optimizer.param_groups:
                if learning_rate is not None:
                    group["lr"] = learning_rate
                if weight_decay is not None:
                    group["weight_decay"] = weight_decay
                if momentum is not None and "momentum" in group:
                    group["momentum"] = momentum
            if learning_rate is not None and self._scheduler is not None and hasattr(self._scheduler, "base_lrs"):
                self._scheduler.base_lrs = [learning_rate for _ in self._scheduler.base_lrs]
            return self.current_hyperparameters()

    def update_learning_rate(self, learning_rate: float) -> None:
        self.update_hyperparameters(learning_rate=learning_rate)

    def current_hyperparameters(self) -> dict[str, float | None]:
        if self._optimizer is None or not self._optimizer.param_groups:
            return {
                "learning_rate": self.config.optimizer.learning_rate,
                "weight_decay": self.config.optimizer.weight_decay,
                "momentum": self.config.optimizer.momentum,
            }
        group = self._optimizer.param_groups[0]
        return {
            "learning_rate": group.get("lr"),
            "weight_decay": group.get("weight_decay"),
            "momentum": group.get("momentum"),
        }

    def run(self, status_callback: Any | None = None) -> TrainResult:
        import torch

        seed_everything(self.config.seed)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if not self.config.resume_checkpoint:
            self._reset_fresh_run_artifacts()
        save_resolved_config(self.run_dir / "config.json", self.config)

        train_loader, val_loader = build_dataloaders(self.config)
        model = build_model(self.config, train_loader)
        criterion = build_loss(self.config)
        device = torch.device(resolve_device(self.config.device))
        model.to(device)
        optimizer = build_optimizer(self.config, model.parameters())
        scheduler = build_scheduler(self.config, optimizer)
        self._optimizer = optimizer
        self._scheduler = scheduler
        self._write_status("running", message="starting")
        self._poll_runtime_hyperparameters(epoch=0, global_step=0, status_callback=status_callback)

        start_epoch = 1
        global_step = 0
        best_metric: float | None = None
        last_epoch = 0
        if self.config.resume_checkpoint:
            checkpoint = load_checkpoint(self.config.resume_checkpoint, map_location=str(device))
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            if scheduler is not None and checkpoint.get("scheduler") is not None:
                scheduler.load_state_dict(checkpoint["scheduler"])
            start_epoch = int(checkpoint["epoch"]) + 1
            global_step = int(checkpoint["global_step"])
            best_metric = checkpoint.get("best_metric")
            restore_rng_state(checkpoint.get("rng_state"))
            last_epoch = max(0, start_epoch - 1)
            self._write_status("running", epoch=last_epoch, global_step=global_step, message="resumed")

        last_epoch = max(last_epoch, start_epoch - 1)
        for epoch in range(start_epoch, self.config.epochs + 1):
            if self.stop_event.is_set():
                break
            last_epoch = epoch
            train_loss, global_step = self._train_epoch(
                model=model,
                train_loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
                global_step=global_step,
                status_callback=status_callback,
            )
            metric: dict[str, Any] = {
                "type": "train",
                "epoch": epoch,
                "global_step": global_step,
                "loss": train_loss,
            }
            self._emit_metric(metric, status_callback=status_callback)

            val_loss = None
            if val_loader is not None and not self.stop_event.is_set():
                val_loss = self._validate(model, val_loader, criterion, device)
                val_metric = {
                    "type": "val",
                    "epoch": epoch,
                    "global_step": global_step,
                    "loss": val_loss,
                }
                self._emit_metric(val_metric, status_callback=status_callback)

            if scheduler is not None:
                scheduler.step()
                self._emit_hyperparameter_metric(
                    epoch=epoch,
                    global_step=global_step,
                    status_callback=status_callback,
                )

            monitored = val_loss if val_loss is not None else train_loss
            next_best_metric = best_metric
            if next_best_metric is None or monitored < next_best_metric:
                next_best_metric = monitored
            save_checkpoint(
                self.latest_path,
                config=self.config,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                global_step=global_step,
                best_metric=next_best_metric,
            )
            if best_metric != next_best_metric:
                best_metric = next_best_metric
                save_checkpoint(
                    self.best_path,
                    config=self.config,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    global_step=global_step,
                    best_metric=best_metric,
                )

        final_status = "stopped" if self.stop_event.is_set() else "completed"
        self._write_status(final_status, epoch=last_epoch, global_step=global_step, message=final_status)
        return TrainResult(epoch=last_epoch, global_step=global_step, best_metric=best_metric)

    def _train_epoch(
        self,
        *,
        model: Any,
        train_loader: Any,
        criterion: Any,
        optimizer: Any,
        device: Any,
        epoch: int,
        global_step: int,
        status_callback: Any | None,
    ) -> tuple[float, int]:
        import torch

        model.train()
        total_loss = 0.0
        batches = 0
        for batch in train_loader:
            if self.stop_event.is_set():
                break
            self.pause_event.wait()
            self._poll_runtime_hyperparameters(epoch=epoch, global_step=global_step, status_callback=status_callback)
            inputs, targets = _unpack_batch(batch)
            inputs = _move_to_device(inputs, device)
            targets = _move_to_device(targets, device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            global_step += 1
            batches += 1
            total_loss += float(loss.detach().cpu().item())
            metric = {
                "type": "train_step",
                "epoch": epoch,
                "global_step": global_step,
                "loss": total_loss / batches,
            }
            self._emit_metric(metric, status_callback=status_callback)
        return total_loss / max(1, batches), global_step

    def _validate(self, model: Any, val_loader: Any, criterion: Any, device: Any) -> float:
        import torch

        model.eval()
        total_loss = 0.0
        batches = 0
        with torch.no_grad():
            for batch in val_loader:
                inputs, targets = _unpack_batch(batch)
                inputs = _move_to_device(inputs, device)
                targets = _move_to_device(targets, device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                total_loss += float(loss.detach().cpu().item())
                batches += 1
        return total_loss / max(1, batches)

    def _poll_runtime_hyperparameters(self, *, epoch: int, global_step: int, status_callback: Any | None) -> None:
        if not self.controls_path.exists():
            return
        mtime = self.controls_path.stat().st_mtime
        if self._controls_mtime == mtime:
            return
        self._controls_mtime = mtime
        try:
            controls = RuntimeHyperparameters(**read_json(self.controls_path))
        except Exception as exc:
            self._write_status("running", epoch=epoch, global_step=global_step, message=f"invalid controls: {exc}")
            return
        values = controls.model_dump(exclude_none=True)
        current = self.update_hyperparameters(**values)
        self._emit_hyperparameter_metric(
            epoch=epoch,
            global_step=global_step,
            status_callback=status_callback,
            values=current,
        )

    def _emit_hyperparameter_metric(
        self,
        *,
        epoch: int,
        global_step: int,
        status_callback: Any | None,
        values: dict[str, float | None] | None = None,
    ) -> None:
        current = values if values is not None else self.current_hyperparameters()
        metric = {
            "type": "hparams",
            "epoch": epoch,
            "global_step": global_step,
            **current,
        }
        self._emit_metric(metric, status_callback=status_callback)

    def _emit_metric(self, metric: dict[str, Any], *, status_callback: Any | None) -> None:
        append_metric(self.metrics_path, metric)
        if status_callback:
            status_callback(metric)
        self._write_status_from_metric(metric)

    def _write_status_from_metric(self, metric: dict[str, Any]) -> None:
        status = "running"
        epoch = int(metric.get("epoch", 0))
        global_step = int(metric.get("global_step", 0))
        latest_train_loss = None
        latest_val_loss = None
        if metric["type"].startswith("train"):
            latest_train_loss = float(metric["loss"])
        elif metric["type"] == "val":
            latest_val_loss = float(metric["loss"])
        self._write_status(
            status,
            epoch=epoch,
            global_step=global_step,
            latest_train_loss=latest_train_loss,
            latest_val_loss=latest_val_loss,
            message="running",
        )

    def _write_status(
        self,
        status: str,
        *,
        epoch: int = 0,
        global_step: int = 0,
        latest_train_loss: float | None = None,
        latest_val_loss: float | None = None,
        message: str = "",
    ) -> None:
        previous = read_json(self.status_path)
        payload = {
            "status": status,
            "run_name": self.config.run_name,
            "epoch": epoch or int(previous.get("epoch", 0)),
            "global_step": global_step or int(previous.get("global_step", 0)),
            "latest_train_loss": latest_train_loss
            if latest_train_loss is not None
            else previous.get("latest_train_loss"),
            "latest_val_loss": latest_val_loss if latest_val_loss is not None else previous.get("latest_val_loss"),
            "message": message,
            "updated_at": time.time(),
            **self.current_hyperparameters(),
        }
        write_json(self.status_path, payload)

    def _reset_fresh_run_artifacts(self) -> None:
        for path in (self.metrics_path, self.status_path, self.latest_path, self.best_path):
            path.unlink(missing_ok=True)


class TrainingService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._trainer: Trainer | None = None
        self._thread: threading.Thread | None = None
        self._snapshot = StatusSnapshot(status="idle")
        self._metrics: list[dict[str, Any]] = []
        self._condition = threading.Condition()

    def status(self) -> StatusSnapshot:
        with self._lock:
            return self._snapshot.model_copy()

    def metrics(self, run_name: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            current = self._snapshot.run_name
            in_memory = list(self._metrics)
        if run_name is None or run_name == current:
            return in_memory
        return read_metrics(Path("runs") / run_name / "metrics.jsonl")

    def start(self, config: TrainerConfig) -> StatusSnapshot:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("A training run is already active")
            self._metrics = []
            self._snapshot = StatusSnapshot(status="running", run_name=config.run_name, message="starting")
            trainer = Trainer(config)
            self._trainer = trainer
            self._thread = threading.Thread(target=self._run_thread, args=(trainer,), daemon=True)
            self._thread.start()
            return self._snapshot.model_copy()

    def pause(self) -> StatusSnapshot:
        with self._lock:
            if self._trainer is None or self._thread is None or not self._thread.is_alive():
                raise RuntimeError("No active training run")
            self._trainer.pause()
            self._snapshot.status = "paused"
            self._snapshot.message = "paused"
            return self._snapshot.model_copy()

    def resume(self) -> StatusSnapshot:
        with self._lock:
            if self._trainer is None or self._thread is None or not self._thread.is_alive():
                raise RuntimeError("No active training run")
            self._trainer.resume()
            self._snapshot.status = "running"
            self._snapshot.message = "running"
            return self._snapshot.model_copy()

    def stop(self) -> StatusSnapshot:
        with self._lock:
            if self._trainer is None or self._thread is None or not self._thread.is_alive():
                self._snapshot.status = "stopped"
                self._snapshot.message = "stopped"
                return self._snapshot.model_copy()
            self._trainer.stop()
            self._snapshot.status = "stopping"
            self._snapshot.message = "stopping"
            return self._snapshot.model_copy()

    def update_learning_rate(self, learning_rate: float) -> StatusSnapshot:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        with self._lock:
            if self._trainer is None or self._thread is None or not self._thread.is_alive():
                raise RuntimeError("No active training run")
            self._trainer.update_learning_rate(learning_rate)
            self._snapshot.message = f"learning rate set to {learning_rate}"
            self._snapshot.learning_rate = learning_rate
            return self._snapshot.model_copy()

    def update_hyperparameters(self, controls: RuntimeHyperparameters) -> StatusSnapshot:
        with self._lock:
            if self._trainer is None or self._thread is None or not self._thread.is_alive():
                raise RuntimeError("No active training run")
            current = self._trainer.update_hyperparameters(**controls.model_dump(exclude_none=True))
            self._snapshot.learning_rate = current["learning_rate"]
            self._snapshot.weight_decay = current["weight_decay"]
            self._snapshot.momentum = current["momentum"]
            self._snapshot.message = "runtime hyperparameters updated"
            return self._snapshot.model_copy()

    def wait_for_metric(self, timeout: float | None = None) -> dict[str, Any] | None:
        with self._condition:
            if not self._condition.wait_for(lambda: bool(self._metrics), timeout=timeout):
                return None
            return self._metrics[-1]

    def _run_thread(self, trainer: Trainer) -> None:
        try:
            result = trainer.run(status_callback=self._record_metric)
            with self._lock:
                if self._snapshot.status == "stopping":
                    self._snapshot.status = "stopped"
                    self._snapshot.message = "stopped"
                else:
                    self._snapshot.status = "completed"
                    self._snapshot.message = f"completed at step {result.global_step}"
                self._trainer = None
        except Exception as exc:
            with self._lock:
                self._snapshot.status = "failed"
                self._snapshot.message = str(exc)
                self._trainer = None

    def _record_metric(self, metric: dict[str, Any]) -> None:
        with self._lock:
            self._metrics.append(metric)
            self._snapshot.epoch = int(metric.get("epoch", self._snapshot.epoch))
            self._snapshot.global_step = int(metric.get("global_step", self._snapshot.global_step))
            if metric["type"].startswith("train"):
                self._snapshot.latest_train_loss = float(metric["loss"])
            elif metric["type"] == "val":
                self._snapshot.latest_val_loss = float(metric["loss"])
            elif metric["type"] == "hparams":
                self._snapshot.learning_rate = metric.get("learning_rate")
                self._snapshot.weight_decay = metric.get("weight_decay")
                self._snapshot.momentum = metric.get("momentum")
            if self._snapshot.status != "paused":
                self._snapshot.status = "running"
                self._snapshot.message = "running"
        with self._condition:
            self._condition.notify_all()


def _unpack_batch(batch: Any) -> tuple[Any, Any]:
    if isinstance(batch, dict):
        return batch["inputs"], batch["targets"]
    return batch[0], batch[1]


def _move_to_device(value: Any, device: Any) -> Any:
    if hasattr(value, "to"):
        return value.to(device)
    if isinstance(value, (list, tuple)):
        return type(value)(_move_to_device(item, device) for item in value)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    return value


def reset_run_dir(run_dir: Path) -> None:
    if run_dir.exists():
        shutil.rmtree(run_dir)
