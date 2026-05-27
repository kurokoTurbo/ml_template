from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from vision_template.checkpoints import read_json, read_metrics, write_json
from vision_template.config import RuntimeHyperparameters
from vision_template.trainer import TrainingService

app = FastAPI(title="Vision Template Monitor")
service = TrainingService()


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML


@app.get("/api/status")
def get_status(
    run_name: str = Query(default="default"),
    checkpoint_dir: str = Query(default="runs"),
) -> dict[str, Any]:
    return _monitor_snapshot(_run_dir(checkpoint_dir, run_name))


@app.get("/api/runs")
def get_runs(checkpoint_dir: str = Query(default="runs")) -> dict[str, Any]:
    root = Path(checkpoint_dir)
    if not root.exists():
        return {"checkpoint_dir": str(root), "runs": []}
    if not root.is_dir():
        raise HTTPException(status_code=422, detail="checkpoint_dir must be a directory")
    try:
        runs = sorted(
            [
                entry.name
                for entry in root.iterdir()
                if entry.is_dir() and not entry.name.startswith((".", "_"))
            ],
            key=str.casefold,
        )
    except OSError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"checkpoint_dir": str(root), "runs": runs}


@app.get("/api/metrics")
def get_metrics(
    run_name: str = Query(default="default"),
    checkpoint_dir: str = Query(default="runs"),
) -> list[dict[str, Any]]:
    return read_metrics(_run_dir(checkpoint_dir, run_name) / "metrics.jsonl")


@app.post("/api/hyperparameters")
def update_hyperparameters(
    update: RuntimeHyperparameters,
    run_name: str = Query(default="default"),
    checkpoint_dir: str = Query(default="runs"),
) -> dict[str, Any]:
    run_dir = _run_dir(checkpoint_dir, run_name)
    write_json(run_dir / "controls.json", update.model_dump(exclude_none=True))

    active = service.status()
    if active.run_name == run_name and active.status in {"running", "paused"}:
        try:
            service.update_hyperparameters(update)
        except RuntimeError:
            pass

    snapshot = _monitor_snapshot(run_dir)
    snapshot["message"] = "runtime hyperparameters saved"
    return snapshot


@app.post("/api/learning-rate")
def update_learning_rate(
    update: RuntimeHyperparameters,
    run_name: str = Query(default="default"),
    checkpoint_dir: str = Query(default="runs"),
) -> dict[str, Any]:
    if update.learning_rate is None:
        raise HTTPException(status_code=422, detail="learning_rate is required")
    return update_hyperparameters(update, run_name=run_name, checkpoint_dir=checkpoint_dir)


def _run_dir(checkpoint_dir: str, run_name: str) -> Path:
    run_name = run_name.strip()
    if not run_name:
        raise HTTPException(status_code=422, detail="run_name cannot be empty")
    if any(part in run_name for part in ("/", "\\", "..")):
        raise HTTPException(status_code=422, detail="run_name must be a simple directory name")
    return Path(checkpoint_dir) / run_name


def _monitor_snapshot(run_dir: Path) -> dict[str, Any]:
    status_path = run_dir / "status.json"
    controls_path = run_dir / "controls.json"
    status = read_json(status_path)
    config_hparams = _config_hyperparameters(run_dir)
    control_hparams = read_json(controls_path)
    metrics = read_metrics(run_dir / "metrics.jsonl")

    snapshot: dict[str, Any] = {
        "status": "idle",
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "epoch": 0,
        "global_step": 0,
        "latest_train_loss": None,
        "latest_val_loss": None,
        "learning_rate": config_hparams.get("learning_rate"),
        "weight_decay": config_hparams.get("weight_decay"),
        "momentum": config_hparams.get("momentum"),
        "message": "",
    }
    snapshot.update({key: value for key, value in status.items() if key in snapshot or key == "updated_at"})
    _apply_metric_summary(snapshot, metrics)
    if _controls_are_pending(controls_path, status_path):
        for key in ("learning_rate", "weight_decay", "momentum"):
            if key in control_hparams:
                snapshot[key] = control_hparams[key]
    if not run_dir.exists():
        snapshot["status"] = "missing"
        snapshot["message"] = "run directory not found"
    return snapshot


def _controls_are_pending(controls_path: Path, status_path: Path) -> bool:
    if not controls_path.exists():
        return False
    if not status_path.exists():
        return True
    return controls_path.stat().st_mtime > status_path.stat().st_mtime


def _config_hyperparameters(run_dir: Path) -> dict[str, Any]:
    config = read_json(run_dir / "config.json")
    optimizer = config.get("optimizer", {})
    return {
        "learning_rate": optimizer.get("learning_rate"),
        "weight_decay": optimizer.get("weight_decay"),
        "momentum": optimizer.get("momentum"),
    }


def _apply_metric_summary(snapshot: dict[str, Any], metrics: list[dict[str, Any]]) -> None:
    for metric in metrics:
        if "epoch" in metric:
            snapshot["epoch"] = int(metric["epoch"])
        if "global_step" in metric:
            snapshot["global_step"] = int(metric["global_step"])
        if metric.get("type", "").startswith("train") and "loss" in metric:
            snapshot["latest_train_loss"] = float(metric["loss"])
        elif metric.get("type") == "val" and "loss" in metric:
            snapshot["latest_val_loss"] = float(metric["loss"])
        elif metric.get("type") == "hparams":
            for key in ("learning_rate", "weight_decay", "momentum"):
                if key in metric:
                    snapshot[key] = metric[key]
    if metrics and snapshot["status"] == "idle":
        snapshot["status"] = "unknown"


HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Training Monitor</title>
  <style>
    :root { color-scheme: light; font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    body { margin: 0; background: #f7f8fb; color: #1c2430; }
    main { max-width: 1180px; margin: 0 auto; padding: 24px; }
    header { display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; margin-bottom: 18px; }
    h1 { font-size: 28px; line-height: 1.1; margin: 0; letter-spacing: 0; }
    .layout { display: grid; grid-template-columns: 340px 1fr; gap: 18px; align-items: start; }
    section, form { background: #fff; border: 1px solid #dce2ea; border-radius: 8px; padding: 16px; }
    form { display: grid; gap: 12px; }
    fieldset { border: 0; padding: 0; margin: 0; display: grid; gap: 12px; }
    legend { font-weight: 700; margin-bottom: 2px; color: #253142; }
    label { display: grid; gap: 5px; font-size: 12px; color: #4b5a6d; }
    input, select { min-width: 0; border: 1px solid #c8d1dc; border-radius: 6px; padding: 8px 9px; font: inherit; background: #fff; color: #1c2430; }
    .actions { display: flex; flex-wrap: wrap; gap: 8px; }
    button { border: 1px solid #1d4f91; background: #2368bd; color: white; border-radius: 6px; padding: 8px 12px; font-weight: 700; cursor: pointer; }
    button.secondary { background: #fff; color: #1d4f91; }
    .status-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-bottom: 16px; }
    .stat { border: 1px solid #dce2ea; border-radius: 8px; padding: 10px; background: #fbfcfe; min-height: 54px; }
    .stat small { display: block; color: #657386; font-size: 11px; }
    .stat strong { display: block; margin-top: 4px; font-size: 18px; overflow-wrap: anywhere; }
    canvas { width: 100%; height: 360px; border: 1px solid #dce2ea; border-radius: 8px; background: #ffffff; }
    .message { min-height: 20px; color: #5b2b16; text-align: right; }
    @media (max-width: 900px) {
      main { padding: 14px; }
      .layout { grid-template-columns: 1fr; }
      .status-grid { grid-template-columns: 1fr 1fr; }
      .message { text-align: left; }
      header { display: grid; }
    }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Training Monitor</h1>
      <div class="message" id="message"></div>
    </header>
    <div class="layout">
      <form id="controlForm">
        <fieldset>
          <legend>Run</legend>
          <label>Checkpoint dir <input name="checkpoint_dir" value="runs"></label>
          <label>Run <select name="run_name" id="runSelect"><option value="default">default</option></select></label>
          <div class="actions">
            <button class="secondary" type="button" id="refreshRunsBtn">Refresh runs</button>
            <button class="secondary" type="button" id="loadBtn">Load</button>
          </div>
        </fieldset>
        <fieldset>
          <legend>Optimizer</legend>
          <label>Learning rate <input name="learning_rate" type="number" step="any" min="0"></label>
          <label>Weight decay <input name="weight_decay" type="number" step="any" min="0"></label>
          <label>Momentum <input name="momentum" type="number" step="any" min="0"></label>
          <div class="actions">
            <button type="submit">Apply</button>
          </div>
        </fieldset>
      </form>
      <section>
        <div class="status-grid">
          <div class="stat"><small>Status</small><strong id="status">idle</strong></div>
          <div class="stat"><small>Epoch</small><strong id="epoch">0</strong></div>
          <div class="stat"><small>Step</small><strong id="step">0</strong></div>
          <div class="stat"><small>Loss</small><strong id="loss">-</strong></div>
          <div class="stat"><small>LR</small><strong id="lr">-</strong></div>
          <div class="stat"><small>Weight decay</small><strong id="wd">-</strong></div>
          <div class="stat"><small>Momentum</small><strong id="momentum">-</strong></div>
          <div class="stat"><small>Run</small><strong id="run">default</strong></div>
        </div>
        <canvas id="chart" width="900" height="360"></canvas>
      </section>
    </div>
  </main>
  <script>
    const form = document.getElementById('controlForm');
    const message = document.getElementById('message');
    const runSelect = document.getElementById('runSelect');
    const metrics = [];
    const ctx = document.getElementById('chart').getContext('2d');
    const runtimeFields = ['learning_rate', 'weight_decay', 'momentum'];

    function text(name) { return String(new FormData(form).get(name) || '').trim(); }
    function optionalNumber(name) {
      const value = text(name);
      return value === '' ? undefined : Number(value);
    }
    function query() {
      return new URLSearchParams({ run_name: text('run_name'), checkpoint_dir: text('checkpoint_dir') });
    }
    function checkpointQuery() {
      return new URLSearchParams({ checkpoint_dir: text('checkpoint_dir') });
    }
    function format(value) {
      return value === null || value === undefined ? '-' : String(value);
    }
    async function post(path, body) {
      const response = await fetch(`${path}?${query()}`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'request failed');
      return data;
    }
    async function refresh({ updateRuntimeFields = false } = {}) {
      const statusResponse = await fetch(`/api/status?${query()}`);
      const status = await statusResponse.json();
      applyStatus(status, { updateRuntimeFields });
      const metricsResponse = await fetch(`/api/metrics?${query()}`);
      metrics.splice(0, metrics.length, ...await metricsResponse.json());
      draw();
    }
    async function refreshRuns({ preserveSelection = true } = {}) {
      const previous = text('run_name') || 'default';
      try {
        const response = await fetch(`/api/runs?${checkpointQuery()}`);
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'failed to load runs');
        const runs = Array.isArray(data.runs) ? data.runs : [];
        const selected = preserveSelection && runs.includes(previous) ? previous : (runs[0] || 'default');
        setRunOptions(runs, selected);
      }
      catch (error) { message.textContent = error.message; }
    }
    function setRunOptions(runs, selected) {
      const values = runs.length ? runs : [selected || 'default'];
      runSelect.replaceChildren();
      for (const value of values) {
        const option = document.createElement('option');
        option.value = value;
        option.textContent = value;
        runSelect.appendChild(option);
      }
      runSelect.value = values.includes(selected) ? selected : values[0];
    }
    function draw() {
      const width = 900;
      const height = 360;
      const plot = { left: 72, top: 34, right: 26, bottom: 58 };
      const plotWidth = width - plot.left - plot.right;
      const plotHeight = height - plot.top - plot.bottom;
      const series = [
        { type: 'train_step', label: 'Training loss', color: '#2368bd' },
        { type: 'val', label: 'Validation loss', color: '#c64533' },
      ];
      const points = metrics
        .filter(m => (m.type === 'train_step' || m.type === 'val') && Number.isFinite(m.loss))
        .map(m => ({
          ...m,
          epoch: Number.isFinite(m.epoch) ? m.epoch : undefined,
          global_step: Number.isFinite(m.global_step) ? m.global_step : 0,
        }));
      const maxStep = Math.max(...points.map(p => p.global_step), 1);
      const maxLoss = Math.max(...points.map(p => p.loss), 1);
      const xTicks = makeStepEpochTicks(points, maxStep);
      const yTicks = makeTicks(0, maxLoss, 5);
      const xFor = step => plot.left + (step / maxStep) * plotWidth;
      const yFor = loss => plot.top + plotHeight - (loss / maxLoss) * plotHeight;

      ctx.clearRect(0, 0, width, height);
      ctx.font = '12px Inter, system-ui, sans-serif';
      ctx.textBaseline = 'middle';
      ctx.lineWidth = 1;

      ctx.strokeStyle = '#d6dde7';
      ctx.beginPath();
      for (const tick of xTicks) {
        const x = xFor(tick);
        ctx.moveTo(x, plot.top);
        ctx.lineTo(x, plot.top + plotHeight);
      }
      for (const tick of yTicks) {
        const y = yFor(tick);
        ctx.moveTo(plot.left, y);
        ctx.lineTo(plot.left + plotWidth, y);
      }
      ctx.stroke();

      ctx.strokeStyle = '#7c8898';
      ctx.beginPath();
      ctx.moveTo(plot.left, plot.top);
      ctx.lineTo(plot.left, plot.top + plotHeight);
      ctx.lineTo(plot.left + plotWidth, plot.top + plotHeight);
      ctx.stroke();

      ctx.fillStyle = '#4b5a6d';
      ctx.textAlign = 'center';
      for (const tick of xTicks) {
        const x = xFor(tick.step);
        ctx.beginPath();
        ctx.moveTo(x, plot.top + plotHeight);
        ctx.lineTo(x, plot.top + plotHeight + 5);
        ctx.stroke();
        ctx.fillText(formatTick(tick.step), x, plot.top + plotHeight + 18);
        if (tick.epoch !== undefined) ctx.fillText(`epoch ${tick.epoch}`, x, plot.top + plotHeight + 34);
      }
      ctx.textAlign = 'right';
      for (const tick of yTicks) {
        const y = yFor(tick);
        ctx.beginPath();
        ctx.moveTo(plot.left - 5, y);
        ctx.lineTo(plot.left, y);
        ctx.stroke();
        ctx.fillText(formatTick(tick), plot.left - 10, y);
      }

      ctx.fillStyle = '#253142';
      ctx.textAlign = 'center';
      ctx.fillText('Global step / epoch', plot.left + plotWidth / 2, height - 10);
      ctx.save();
      ctx.translate(18, plot.top + plotHeight / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText('Loss', 0, 0);
      ctx.restore();

      let legendX = plot.left;
      for (const item of series) {
        ctx.strokeStyle = item.color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(legendX, 16);
        ctx.lineTo(legendX + 24, 16);
        ctx.stroke();
        ctx.fillStyle = item.color;
        ctx.beginPath();
        ctx.arc(legendX + 12, 16, 3, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#253142';
        ctx.textAlign = 'left';
        ctx.fillText(item.label, legendX + 32, 16);
        legendX += ctx.measureText(item.label).width + 68;
      }

      if (!points.length) return;
      function line(type, color) {
        const values = points.filter(p => p.type === type);
        if (!values.length) return;
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        values.forEach((p, i) => {
          const x = xFor(p.global_step);
          const y = yFor(p.loss);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
        for (const p of values) {
          ctx.beginPath();
          ctx.arc(xFor(p.global_step), yFor(p.loss), 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      for (const item of series) line(item.type, item.color);
    }
    function makeTicks(min, max, count) {
      const step = max <= min ? 1 : (max - min) / count;
      return Array.from({ length: count + 1 }, (_, index) => min + step * index);
    }
    function makeStepEpochTicks(points, maxStep) {
      const epochByStep = new Map([[0, undefined]]);
      for (const point of points) {
        if (point.epoch !== undefined) epochByStep.set(point.global_step, point.epoch);
      }
      const ticks = [...epochByStep.entries()]
        .sort((left, right) => left[0] - right[0])
        .map(([step, epoch]) => ({ step, epoch }));
      if (ticks.length >= 2 && ticks.length <= 6) return ticks;
      return makeTicks(0, maxStep, 5).map(step => ({
        step,
        epoch: nearestEpoch(points, step),
      }));
    }
    function nearestEpoch(points, step) {
      let nearest;
      for (const point of points) {
        if (point.epoch === undefined) continue;
        if (nearest === undefined || Math.abs(point.global_step - step) < Math.abs(nearest.global_step - step)) {
          nearest = point;
        }
      }
      return nearest?.epoch;
    }
    function formatTick(value) {
      if (value >= 100) return String(Math.round(value));
      if (value >= 10) return value.toFixed(1).replace(/\\.0$/, '');
      return value.toFixed(2).replace(/\\.?0+$/, '');
    }
    function applyStatus(status, { updateRuntimeFields = false } = {}) {
      document.getElementById('status').textContent = status.status;
      document.getElementById('epoch').textContent = status.epoch;
      document.getElementById('step').textContent = status.global_step;
      document.getElementById('loss').textContent = format(status.latest_val_loss ?? status.latest_train_loss);
      document.getElementById('lr').textContent = format(status.learning_rate);
      document.getElementById('wd').textContent = format(status.weight_decay);
      document.getElementById('momentum').textContent = format(status.momentum);
      document.getElementById('run').textContent = status.run_name;
      message.textContent = status.message || '';
      if (updateRuntimeFields) syncRuntimeFields(status);
    }
    function syncRuntimeFields(status) {
      for (const name of runtimeFields) {
        if (status[name] !== null && status[name] !== undefined) form.elements[name].value = status[name];
      }
    }
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      const body = {};
      for (const name of runtimeFields) {
        const value = optionalNumber(name);
        if (value !== undefined) body[name] = value;
      }
      try {
        const status = await post('/api/hyperparameters', body);
        applyStatus(status, { updateRuntimeFields: true });
        await refresh();
      }
      catch (error) { message.textContent = error.message; }
    });
    document.getElementById('refreshRunsBtn').onclick = async () => {
      await refreshRuns();
    };
    document.getElementById('loadBtn').onclick = async () => {
      metrics.length = 0;
      await refresh({ updateRuntimeFields: true });
    };
    runSelect.addEventListener('change', async () => {
      metrics.length = 0;
      await refresh({ updateRuntimeFields: true });
    });
    form.elements.checkpoint_dir.addEventListener('change', async () => {
      metrics.length = 0;
      await refreshRuns({ preserveSelection: false });
      await refresh({ updateRuntimeFields: true });
    });
    setInterval(refresh, 1000);
    refreshRuns().then(() => refresh({ updateRuntimeFields: true }));
  </script>
</body>
</html>
"""
