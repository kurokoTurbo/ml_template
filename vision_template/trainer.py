from __future__ import annotations

import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vision_template.checkpoints import (
    append_metric,
    load_checkpoint,
    read_metrics,
    restore_rng_state,
    save_checkpoint,
    save_resolved_config,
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
from vision_template.config import StatusSnapshot, TrainerConfig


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
        self.pause_event = threading.Event()
        self.stop_event = threading.Event()
        self.pause_event.set()
        self._optimizer: Any = None

    def pause(self) -> None:
        self.pause_event.clear()

    def resume(self) -> None:
        self.pause_event.set()

    def stop(self) -> None:
        self.stop_event.set()
        self.pause_event.set()

    def update_learning_rate(self, learning_rate: float) -> None:
        if self._optimizer is None:
            return
        for group in self._optimizer.param_groups:
            group["lr"] = learning_rate

    def run(self, status_callback: Any | None = None) -> TrainResult:
        import torch

        seed_everything(self.config.seed)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        save_resolved_config(self.run_dir / "config.json", self.config)

        train_loader, val_loader = build_dataloaders(self.config)
        model = build_model(self.config, train_loader)
        criterion = build_loss(self.config)
        device = torch.device(resolve_device(self.config.device))
        model.to(device)
        optimizer = build_optimizer(self.config, model.parameters())
        scheduler = build_scheduler(self.config, optimizer)
        self._optimizer = optimizer

        start_epoch = 1
        global_step = 0
        best_metric: float | None = None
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
            append_metric(self.metrics_path, metric)
            if status_callback:
                status_callback(metric)

            val_loss = None
            if val_loader is not None and not self.stop_event.is_set():
                val_loss = self._validate(model, val_loader, criterion, device)
                val_metric = {
                    "type": "val",
                    "epoch": epoch,
                    "global_step": global_step,
                    "loss": val_loss,
                }
                append_metric(self.metrics_path, val_metric)
                if status_callback:
                    status_callback(val_metric)

            if scheduler is not None:
                scheduler.step()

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
            if status_callback:
                status_callback(metric)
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
