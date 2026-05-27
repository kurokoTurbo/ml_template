#!/usr/bin/env bash
set -Eeuo pipefail

INSTANCE_ID="${INSTANCE_ID:-37944265}"
SSH_USER="${SSH_USER:-root}"
SSH_HOST="${SSH_HOST:-ssh5.vast.ai}"
SSH_PORT="${SSH_PORT:-22857}"
REMOTE_DIR="${REMOTE_DIR:-/workspace/rag_template}"

APP_HOST="${APP_HOST:-0.0.0.0}"
APP_PORT="${APP_PORT:-8000}"
DATABASE_URL="${DATABASE_URL:-postgresql://rag:rag@localhost:5432/rag}"
PGVECTOR_REF="${PGVECTOR_REF:-master}"
KILL_APP_PORT="${KILL_APP_PORT:-1}"
RUN_TESTS="${RUN_TESTS:-0}"
ENABLE_PUBLIC_TUNNEL="${ENABLE_PUBLIC_TUNNEL:-1}"
RESTART_PUBLIC_TUNNEL="${RESTART_PUBLIC_TUNNEL:-0}"
USE_VASTAI_CLI="${USE_VASTAI_CLI:-0}"

log() {
  printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "missing required local command: $1"
}

shell_quote() {
  printf '%q' "$1"
}

resolve_vastai_ssh() {
  require_cmd vastai
  local ssh_url without_scheme user_host
  ssh_url="$(vastai ssh-url "$INSTANCE_ID" | tail -n 1)"
  [[ "$ssh_url" == ssh://*@*:* ]] || die "unexpected vastai ssh-url output: $ssh_url"

  without_scheme="${ssh_url#ssh://}"
  user_host="${without_scheme%:*}"
  SSH_PORT="${without_scheme##*:}"
  SSH_USER="${user_host%@*}"
  SSH_HOST="${user_host#*@}"
}

if [[ "$USE_VASTAI_CLI" == "1" ]]; then
  log "Resolving SSH endpoint from Vast.ai instance ${INSTANCE_ID}"
  resolve_vastai_ssh
fi

require_cmd ssh
require_cmd tar

SSH_OPTS=(
  -p "$SSH_PORT"
  -o StrictHostKeyChecking=accept-new
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=4
)

REMOTE="${SSH_USER}@${SSH_HOST}"

ssh_remote() {
  ssh "${SSH_OPTS[@]}" "$REMOTE" "$@"
}

log "Checking SSH connection to ${REMOTE} on port ${SSH_PORT}"
ssh_remote "true"

log "Creating remote directory ${REMOTE_DIR}"
ssh_remote "mkdir -p $(shell_quote "$REMOTE_DIR")"

log "Uploading project files"
tar \
  --exclude='./.git' \
  --exclude='./.venv' \
  --exclude='./.pytest_cache' \
  --exclude='./.idea' \
  --exclude='./logs' \
  --exclude='*/__pycache__' \
  -czf - . | ssh "${SSH_OPTS[@]}" "$REMOTE" "tar -xzf - -C $(shell_quote "$REMOTE_DIR")"

log "Installing dependencies and starting the app on the Vast.ai instance"
ssh_remote "cd $(shell_quote "$REMOTE_DIR") && APP_HOST=$(shell_quote "$APP_HOST") APP_PORT=$(shell_quote "$APP_PORT") DATABASE_URL=$(shell_quote "$DATABASE_URL") PGVECTOR_REF=$(shell_quote "$PGVECTOR_REF") KILL_APP_PORT=$(shell_quote "$KILL_APP_PORT") RUN_TESTS=$(shell_quote "$RUN_TESTS") ENABLE_PUBLIC_TUNNEL=$(shell_quote "$ENABLE_PUBLIC_TUNNEL") RESTART_PUBLIC_TUNNEL=$(shell_quote "$RESTART_PUBLIC_TUNNEL") bash -s" <<'REMOTE_SCRIPT'
set -Eeuo pipefail

log() {
  printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

process_is_running() {
  local pid="$1" state
  [[ -d "/proc/${pid}" ]] || return 1
  state="$(awk '/^State:/ {print $2}' "/proc/${pid}/status" 2>/dev/null || true)"
  [[ "$state" != "Z" ]]
}

replace_stale_deploy_lock() {
  exec 9>&-
  rm -f run/deploy.lock
  exec 9>run/deploy.lock
  flock -n 9 || die "deploy lock is still held after stale cleanup in ${PWD}"
}

acquire_deploy_lock() {
  mkdir -p logs run
  exec 9>run/deploy.lock

  if command -v flock >/dev/null 2>&1; then
    if ! flock -n 9; then
      local deploy_pid
      deploy_pid="$(cat run/deploy.pid 2>/dev/null || true)"

      if [[ "$deploy_pid" =~ ^[0-9]+$ ]] && process_is_running "$deploy_pid"; then
        log "Waiting for another deploy process ${deploy_pid} to finish"
        flock -w 300 9 || die "another deploy is already running in ${PWD}"
      else
        log "Deploy lock is held without an active deploy process; stopping old services to clear it"
        stop_pid_file run/uvicorn.pid "uvicorn"
        replace_stale_deploy_lock
      fi
    fi
  fi

  printf '%s\n' "$$" > run/deploy.pid
  trap 'rm -f run/deploy.pid' EXIT
}

apt_install() {
  if ! command -v apt-get >/dev/null 2>&1; then
    die "apt-get is not available on this image; install PostgreSQL, build tools, curl, and git manually"
  fi

  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y "$@"
}

ensure_base_packages() {
  local missing=()
  for cmd in curl git make gcc pg_config psql pg_isready; do
    command -v "$cmd" >/dev/null 2>&1 || missing+=("$cmd")
  done

  if ((${#missing[@]} > 0)); then
    log "Installing system packages"
    apt_install \
      ca-certificates \
      curl \
      git \
      build-essential \
      postgresql \
      postgresql-contrib \
      postgresql-server-dev-all
  fi
}

ensure_uv() {
  export PATH="/root/.local/bin:/root/.cargo/bin:$PATH"
  if ! command -v uv >/dev/null 2>&1; then
    log "Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="/root/.local/bin:/root/.cargo/bin:$PATH"
  fi
}

start_postgres() {
  log "Starting PostgreSQL"

  if command -v pg_ctlcluster >/dev/null 2>&1; then
    local cluster version name
    cluster="$(pg_lsclusters --no-header 2>/dev/null | awk 'NR == 1 {print $1 " " $2}')"

    if [[ -n "$cluster" ]]; then
      read -r version name <<<"$cluster"
      pg_ctlcluster "$version" "$name" start || true
    else
      version="$(find /usr/lib/postgresql -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort -V | tail -n 1)"
      [[ -n "$version" ]] || die "could not determine installed PostgreSQL version"
      pg_createcluster "$version" main --start
    fi
  elif command -v service >/dev/null 2>&1; then
    service postgresql start || true
  else
    die "could not find pg_ctlcluster or service to start PostgreSQL"
  fi

  for _ in $(seq 1 30); do
    if pg_isready -h localhost -p 5432 >/dev/null 2>&1; then
      return
    fi
    sleep 1
  done

  die "PostgreSQL did not become ready"
}

ensure_pgvector() {
  local extension_dir
  extension_dir="$(pg_config --sharedir)/extension"

  if [[ ! -f "${extension_dir}/vector.control" ]]; then
    log "Building pgvector from ${PGVECTOR_REF}"
    rm -rf /tmp/pgvector
    if ! git clone --depth 1 --branch "$PGVECTOR_REF" https://github.com/pgvector/pgvector.git /tmp/pgvector; then
      rm -rf /tmp/pgvector
      git clone --depth 1 https://github.com/pgvector/pgvector.git /tmp/pgvector
    fi
    make -C /tmp/pgvector
    make -C /tmp/pgvector install
  fi
}

configure_database() {
  log "Configuring database and vector extension"

  runuser -u postgres -- psql -v ON_ERROR_STOP=1 <<'SQL'
DO $$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'rag') THEN
    CREATE ROLE rag LOGIN PASSWORD 'rag';
  ELSE
    ALTER ROLE rag WITH LOGIN PASSWORD 'rag';
  END IF;
END
$$;

SELECT 'CREATE DATABASE rag OWNER rag'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'rag')\gexec
SQL

  runuser -u postgres -- psql -d rag -v ON_ERROR_STOP=1 <<'SQL'
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;
GRANT ALL PRIVILEGES ON DATABASE rag TO rag;
GRANT ALL ON SCHEMA public TO rag;
SQL
}

prepare_env_file() {
  if [[ ! -f .env ]]; then
    if [[ -f .env.example ]]; then
      cp .env.example .env
    else
      touch .env
    fi
  fi

  local env_tmp
  env_tmp="$(mktemp)"
  awk -v database_url="$DATABASE_URL" '
    BEGIN { replaced = 0 }
    /^DATABASE_URL=/ {
      if (!replaced) {
        print "DATABASE_URL=" database_url
        replaced = 1
      }
      next
    }
    { print }
    END {
      if (!replaced) {
        print ""
        print "DATABASE_URL=" database_url
      }
    }
  ' .env > "$env_tmp"
  mv "$env_tmp" .env
}

install_python_deps() {
  log "Installing Python dependencies"
  uv python install 3.13

  if [[ "$RUN_TESTS" == "1" ]]; then
    uv sync --locked --extra dev --python 3.13
    uv run pytest
  else
    uv sync --locked --python 3.13
  fi
}

health_url() {
  local host="$APP_HOST"
  if [[ "$host" == "0.0.0.0" || "$host" == "::" ]]; then
    host="127.0.0.1"
  fi
  printf 'http://%s:%s/api/health' "$host" "$APP_PORT"
}

stop_pid_file() {
  local pid_file="$1"
  local label="$2"

  if [[ ! -f "$pid_file" ]]; then
    return
  fi

  local old_pid
  old_pid="$(cat "$pid_file" 2>/dev/null || true)"

  if [[ -z "$old_pid" || ! "$old_pid" =~ ^[0-9]+$ ]]; then
    rm -f "$pid_file"
    return
  fi

  if kill -0 "$old_pid" >/dev/null 2>&1; then
    log "Stopping existing ${label} process ${old_pid}"
    kill "$old_pid" || true
    for _ in $(seq 1 10); do
      kill -0 "$old_pid" >/dev/null 2>&1 || break
      sleep 1
    done
    kill -0 "$old_pid" >/dev/null 2>&1 && kill -9 "$old_pid" || true
  fi

  rm -f "$pid_file"
}

start_app() {
  log "Starting uvicorn on ${APP_HOST}:${APP_PORT}"
  mkdir -p logs run
  stop_pid_file run/uvicorn.pid "uvicorn"

  if [[ "$KILL_APP_PORT" == "1" ]]; then
    mapfile -t port_pids < <(.venv/bin/python - "$APP_HOST" "$APP_PORT" <<'PY'
import os
import socket
import sys

host = sys.argv[1]
port = int(sys.argv[2])
targets = {
    f"{port:04X}",
    f"{socket.htons(port):04X}",
}

def inode_matches(path):
    try:
        with open(path, "r", encoding="utf-8") as tcp_file:
            next(tcp_file, None)
            for line in tcp_file:
                parts = line.split()
                if len(parts) < 10:
                    continue
                local_address, state, inode = parts[1], parts[3], parts[9]
                if state != "0A":
                    continue
                _, port_hex = local_address.rsplit(":", 1)
                if port_hex.upper() in targets:
                    yield inode
    except FileNotFoundError:
        return

inodes = set(inode_matches("/proc/net/tcp")) | set(inode_matches("/proc/net/tcp6"))
if not inodes:
    raise SystemExit(0)

for pid in filter(str.isdigit, os.listdir("/proc")):
    fd_dir = f"/proc/{pid}/fd"
    try:
        for fd in os.listdir(fd_dir):
            try:
                target = os.readlink(f"{fd_dir}/{fd}")
            except OSError:
                continue
            if target.startswith("socket:[") and target[8:-1] in inodes:
                print(pid)
                break
    except (FileNotFoundError, PermissionError):
        continue
PY
)

    if ((${#port_pids[@]} > 0)); then
      log "Stopping existing process on port ${APP_PORT}: ${port_pids[*]}"
      kill "${port_pids[@]}" || true
      for _ in $(seq 1 10); do
        remaining=()
        for pid in "${port_pids[@]}"; do
          kill -0 "$pid" >/dev/null 2>&1 && remaining+=("$pid")
        done
        ((${#remaining[@]} == 0)) && break
        sleep 1
      done
      for pid in "${port_pids[@]}"; do
        kill -0 "$pid" >/dev/null 2>&1 && kill -9 "$pid" || true
      done
    fi
  fi

  nohup env DATABASE_URL="$DATABASE_URL" \
    uv run uvicorn rag_template.app:app --host "$APP_HOST" --port "$APP_PORT" \
    9>&- </dev/null \
    > logs/uvicorn.out 2>&1 &
  echo "$!" > run/uvicorn.pid

  for _ in $(seq 1 60); do
    if curl -fsS "$(health_url)" >/dev/null 2>&1; then
      log "App is healthy"
      return
    fi
    sleep 1
  done

  tail -n 80 logs/uvicorn.out >&2 || true
  die "app did not become healthy"
}

ensure_cloudflared() {
  if command -v cloudflared >/dev/null 2>&1; then
    return
  fi

  local machine arch url
  machine="$(uname -m)"
  case "$machine" in
    x86_64|amd64) arch="amd64" ;;
    aarch64|arm64) arch="arm64" ;;
    armv7l|armhf) arch="arm" ;;
    *) die "unsupported architecture for cloudflared: ${machine}" ;;
  esac

  log "Installing cloudflared"
  url="https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${arch}"
  curl -fsSL "$url" -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
}

start_public_tunnel() {
  if [[ "$ENABLE_PUBLIC_TUNNEL" != "1" ]]; then
    rm -f run/public_url
    return
  fi

  ensure_cloudflared
  mkdir -p logs run

  if [[ "$RESTART_PUBLIC_TUNNEL" != "1" && -f run/cloudflared.pid && -f run/public_url ]]; then
    local old_pid public_url
    old_pid="$(cat run/cloudflared.pid 2>/dev/null || true)"
    public_url="$(cat run/public_url 2>/dev/null || true)"

    if [[ "$old_pid" =~ ^[0-9]+$ && -n "$public_url" ]] && kill -0 "$old_pid" >/dev/null 2>&1; then
      if curl -fsS --max-time 10 "${public_url%/}/api/health" >/dev/null 2>&1; then
        log "Keeping existing public Cloudflare tunnel: ${public_url}"
        return
      fi
    fi
  fi

  log "Starting public Cloudflare tunnel"
  stop_pid_file run/cloudflared.pid "cloudflared"
  rm -f run/public_url

  : > logs/cloudflared.out
  nohup cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:${APP_PORT}" \
    9>&- </dev/null \
    > logs/cloudflared.out 2>&1 &
  echo "$!" > run/cloudflared.pid

  for _ in $(seq 1 45); do
    local public_url
    public_url="$(grep -Eo 'https://[[:alnum:]-]+\.trycloudflare\.com' logs/cloudflared.out | tail -n 1 || true)"
    if [[ -n "$public_url" ]]; then
      printf '%s\n' "$public_url" > run/public_url
      log "Public URL: ${public_url}"
      return
    fi
    sleep 1
  done

  tail -n 80 logs/cloudflared.out >&2 || true
  die "public tunnel did not become ready"
}

acquire_deploy_lock
ensure_base_packages
ensure_uv
start_postgres
ensure_pgvector
configure_database
prepare_env_file
install_python_deps
start_app
start_public_tunnel
REMOTE_SCRIPT

PUBLIC_URL="$(ssh_remote "cat $(shell_quote "$REMOTE_DIR")/run/public_url 2>/dev/null || true")"

cat <<EOF

Deploy complete.

App process:
  ssh -p ${SSH_PORT} ${REMOTE} 'cd ${REMOTE_DIR} && tail -f logs/uvicorn.out'
  
Logs:
  ssh -p ${SSH_PORT} ${REMOTE} 'cd ${REMOTE_DIR} && tail -f logs/cloudflared.out'

SSH tunnel fallback:
  ssh -p ${SSH_PORT} ${REMOTE} -L 8080:localhost:${APP_PORT}
  http://localhost:8080

Public access:
  ${PUBLIC_URL:-No Cloudflare tunnel URL was created. Set ENABLE_PUBLIC_TUNNEL=1 or expose internal port ${APP_PORT} in Vast.ai.}
EOF
