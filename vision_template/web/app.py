from __future__ import annotations

import asyncio
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from vision_template.config import TrainerConfig
from vision_template.trainer import TrainingService

app = FastAPI(title="Vision Template Trainer")
service = TrainingService()


class LearningRateUpdate(BaseModel):
    learning_rate: float = Field(gt=0)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    return service.status().model_dump()


@app.get("/api/metrics")
def get_metrics(run_name: str | None = Query(default=None)) -> list[dict[str, Any]]:
    return service.metrics(run_name=run_name)


@app.post("/api/start")
def start(config: TrainerConfig) -> dict[str, Any]:
    try:
        return service.start(config).model_dump()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/pause")
def pause() -> dict[str, Any]:
    try:
        return service.pause().model_dump()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/resume")
def resume() -> dict[str, Any]:
    try:
        return service.resume().model_dump()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/stop")
def stop() -> dict[str, Any]:
    return service.stop().model_dump()


@app.post("/api/learning-rate")
def update_learning_rate(update: LearningRateUpdate) -> dict[str, Any]:
    try:
        return service.update_learning_rate(update.learning_rate).model_dump()
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.websocket("/ws/metrics")
async def metrics_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    sent = 0
    try:
        while True:
            metrics = service.metrics()
            for metric in metrics[sent:]:
                await websocket.send_json(metric)
            sent = len(metrics)
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        return


HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Trainer</title>
  <style>
    :root { color-scheme: light; font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    body { margin: 0; background: #f7f8fb; color: #1c2430; }
    main { max-width: 1180px; margin: 0 auto; padding: 24px; }
    header { display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; margin-bottom: 18px; }
    h1 { font-size: 28px; line-height: 1.1; margin: 0; letter-spacing: 0; }
    .layout { display: grid; grid-template-columns: 420px 1fr; gap: 18px; align-items: start; }
    section, form { background: #fff; border: 1px solid #dce2ea; border-radius: 8px; padding: 16px; }
    form { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    fieldset { border: 0; padding: 0; margin: 0; display: contents; }
    legend { grid-column: 1 / -1; font-weight: 700; margin-top: 4px; color: #253142; }
    label { display: grid; gap: 5px; font-size: 12px; color: #4b5a6d; }
    input, select { min-width: 0; border: 1px solid #c8d1dc; border-radius: 6px; padding: 8px 9px; font: inherit; background: #fff; color: #1c2430; }
    .span { grid-column: 1 / -1; }
    .actions { grid-column: 1 / -1; display: flex; flex-wrap: wrap; gap: 8px; }
    button { border: 1px solid #1d4f91; background: #2368bd; color: white; border-radius: 6px; padding: 8px 12px; font-weight: 700; cursor: pointer; }
    button.secondary { background: #fff; color: #1d4f91; }
    button.warn { border-color: #a83b2c; background: #c64533; }
    .status-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-bottom: 16px; }
    .stat { border: 1px solid #dce2ea; border-radius: 8px; padding: 10px; background: #fbfcfe; }
    .stat small { display: block; color: #657386; font-size: 11px; }
    .stat strong { display: block; margin-top: 4px; font-size: 18px; overflow-wrap: anywhere; }
    canvas { width: 100%; height: 360px; border: 1px solid #dce2ea; border-radius: 8px; background: #ffffff; }
    .message { min-height: 20px; color: #5b2b16; }
    @media (max-width: 900px) {
      main { padding: 14px; }
      .layout { grid-template-columns: 1fr; }
      form { grid-template-columns: 1fr; }
      .status-grid { grid-template-columns: 1fr 1fr; }
    }
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>PyTorch Trainer</h1>
      </div>
      <div class="message" id="message"></div>
    </header>
    <div class="layout">
      <form id="configForm">
        <fieldset>
          <legend>Run</legend>
          <label>Run name <input name="run_name" value="default"></label>
          <label>Device <select name="device"><option>auto</option><option>cpu</option><option>cuda</option></select></label>
          <label>Seed <input name="seed" type="number" value="42"></label>
          <label>Epochs <input name="epochs" type="number" min="1" value="5"></label>
          <label>Batch size <input name="batch_size" type="number" min="1" value="32"></label>
          <label>Workers <input name="workers" type="number" min="0" value="2"></label>
          <label class="span">Checkpoint dir <input name="checkpoint_dir" value="runs"></label>
          <label class="span">Resume checkpoint <input name="resume_checkpoint" placeholder="runs/default/latest.pt"></label>
        </fieldset>
        <fieldset>
          <legend>Optimization</legend>
          <label>Learning rate <input name="learning_rate" type="number" step="0.0001" value="0.001"></label>
          <label>Weight decay <input name="weight_decay" type="number" step="0.0001" value="0"></label>
          <label>Optimizer <select name="optimizer"><option value="adamw">adamw</option><option value="adam">adam</option><option value="sgd">sgd</option></select></label>
          <label>Scheduler <select name="scheduler"><option value="none">none</option><option value="step">step</option><option value="cosine">cosine</option></select></label>
        </fieldset>
        <fieldset>
          <legend>Data</legend>
          <label>Mode <select name="dataset_mode" id="datasetMode"><option value="imagefolder">imagefolder</option><option value="custom">custom</option></select></label>
          <label>Image size <input name="image_size" type="number" min="16" value="224"></label>
          <label class="span">Train dir <input name="train_dir" placeholder="data/train"></label>
          <label class="span">Val dir <input name="val_dir" placeholder="data/val"></label>
          <label class="span">Dataloaders factory <input name="dataloaders_factory" placeholder="my_project.data:create_dataloaders"></label>
          <label class="span">Model factory <input name="model_factory" placeholder="my_project.models:create_model"></label>
          <label class="span">Loss factory <input name="loss_factory" placeholder="my_project.losses:create_loss"></label>
        </fieldset>
        <div class="actions">
          <button type="submit">Start</button>
          <button class="secondary" type="button" id="pauseBtn">Pause</button>
          <button class="secondary" type="button" id="resumeBtn">Resume</button>
          <button class="warn" type="button" id="stopBtn">Stop</button>
          <button class="secondary" type="button" id="lrBtn">Update LR</button>
        </div>
      </form>
      <section>
        <div class="status-grid">
          <div class="stat"><small>Status</small><strong id="status">idle</strong></div>
          <div class="stat"><small>Epoch</small><strong id="epoch">0</strong></div>
          <div class="stat"><small>Step</small><strong id="step">0</strong></div>
          <div class="stat"><small>Loss</small><strong id="loss">-</strong></div>
        </div>
        <canvas id="chart" width="900" height="360"></canvas>
      </section>
    </div>
  </main>
  <script>
    const form = document.getElementById('configForm');
    const message = document.getElementById('message');
    const metrics = [];
    const ctx = document.getElementById('chart').getContext('2d');

    function number(name) { return Number(new FormData(form).get(name)); }
    function text(name) { return String(new FormData(form).get(name) || '').trim(); }
    function configFromForm() {
      const mode = text('dataset_mode');
      return {
        run_name: text('run_name'), seed: number('seed'), device: text('device'),
        epochs: number('epochs'), batch_size: number('batch_size'), workers: number('workers'),
        checkpoint_dir: text('checkpoint_dir'), resume_checkpoint: text('resume_checkpoint'),
        optimizer: { name: text('optimizer'), learning_rate: number('learning_rate'), weight_decay: number('weight_decay') },
        scheduler: { name: text('scheduler') },
        dataset: {
          mode,
          imagefolder: { train_dir: text('train_dir'), val_dir: text('val_dir'), image_size: number('image_size') },
          custom: { dataloaders_factory: text('dataloaders_factory') }
        },
        model: { name: 'resnet18', factory: text('model_factory') },
        loss: { name: 'cross_entropy', factory: text('loss_factory') }
      };
    }
    async function post(path, body) {
      const response = await fetch(path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: body ? JSON.stringify(body) : undefined });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'request failed');
      return data;
    }
    function draw() {
      ctx.clearRect(0, 0, 900, 360);
      ctx.strokeStyle = '#d6dde7'; ctx.beginPath();
      for (let x = 50; x < 890; x += 80) { ctx.moveTo(x, 20); ctx.lineTo(x, 330); }
      for (let y = 30; y < 340; y += 50) { ctx.moveTo(45, y); ctx.lineTo(880, y); }
      ctx.stroke();
      const points = metrics.filter(m => m.type === 'train_step' || m.type === 'val');
      if (!points.length) return;
      const maxStep = Math.max(...points.map(p => p.global_step), 1);
      const maxLoss = Math.max(...points.map(p => p.loss), 1);
      function line(type, color) {
        const values = points.filter(p => p.type === type);
        if (!values.length) return;
        ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
        values.forEach((p, i) => {
          const x = 50 + (p.global_step / maxStep) * 820;
          const y = 330 - (p.loss / maxLoss) * 300;
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
      }
      line('train_step', '#2368bd');
      line('val', '#c64533');
    }
    function applyStatus(status) {
      document.getElementById('status').textContent = status.status;
      document.getElementById('epoch').textContent = status.epoch;
      document.getElementById('step').textContent = status.global_step;
      document.getElementById('loss').textContent = status.latest_val_loss ?? status.latest_train_loss ?? '-';
      message.textContent = status.message || '';
    }
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      try { metrics.length = 0; applyStatus(await post('/api/start', configFromForm())); draw(); }
      catch (error) { message.textContent = error.message; }
    });
    document.getElementById('pauseBtn').onclick = async () => applyStatus(await post('/api/pause'));
    document.getElementById('resumeBtn').onclick = async () => applyStatus(await post('/api/resume'));
    document.getElementById('stopBtn').onclick = async () => applyStatus(await post('/api/stop'));
    document.getElementById('lrBtn').onclick = async () => applyStatus(await post('/api/learning-rate', { learning_rate: number('learning_rate') }));
    setInterval(async () => applyStatus(await (await fetch('/api/status')).json()), 1000);
    const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/metrics`);
    ws.onmessage = event => { metrics.push(JSON.parse(event.data)); draw(); };
  </script>
</body>
</html>
"""
