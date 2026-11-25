#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND="$ROOT/backend"
FRONTEND="$ROOT/frontend"
VENV="$BACKEND/.venv"
PYTHON="${PYTHON:-python3}"
VENV_PY="$VENV/bin/python"
PIDFILE="$ROOT/.deploy.pid"
LOGFILE="${DEPLOY_LOG:-$ROOT/deploy.log}"
HOST="${HOST:-0.0.0.0}"
PORT="${BACKEND_PORT:-8000}"
URL="http://127.0.0.1:$PORT"

usage() {
  cat <<'USAGE'
ChaoXi Foundry (潮汐·铸模) host deployment helper

Usage: ./deploy.sh <command>

Commands:
  setup      Install backend/frontend dependencies and initialize the database
  build      Build the frontend for backend static serving
  start      Run migrations and start the backend (single worker)
  stop       Gracefully stop the running backend
  restart    Restart the backend
  status     Show process and health status
  logs       Follow the deployment log
  doctor     Check Python, Node, ffmpeg, database, ports, disks and GPU
  backup     Dump the database and archive data directories
  upgrade    Reinstall dependencies, migrate, rebuild the UI, restart

Environment:
  HOST              Bind address (default: 0.0.0.0)
  BACKEND_PORT      Backend/frontend port (default: 8000)
  DEPLOY_LOG        Log file (default: ./deploy.log)
  PYTHON            Python executable used for setup (default: python3)
  ROCM_TORCH_INDEX  Override the ROCm PyTorch wheel index during setup
  BACKUP_DIR        Backup root (default: ./backups)
  BACKUP_DIRS       Space-separated directories to archive
                    (default: "uploads storage")
USAGE
}

require_venv() {
  if [ ! -x "$VENV_PY" ]; then
    echo "Backend virtual environment not found: $VENV" >&2
    echo "Run: ./deploy.sh setup" >&2
    exit 1
  fi
}

pid_running() {
  [ -f "$PIDFILE" ] || return 1
  local pid
  pid="$(cat "$PIDFILE" 2>/dev/null || true)"
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

health_check() {
  "$VENV_PY" - "$URL/api/health" <<'PY'
import json
import sys
import urllib.request

try:
    with urllib.request.urlopen(sys.argv[1], timeout=2) as response:
        print(json.loads(response.read()).get("status", "unknown"))
except Exception:
    raise SystemExit(1)
PY
}

port_in_use() {
  "$VENV_PY" - "$PORT" <<'PY'
import socket
import sys

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    sock.bind(("0.0.0.0", int(sys.argv[1])))
except OSError:
    raise SystemExit(0)
finally:
    sock.close()
raise SystemExit(1)
PY
}

ensure_env() {
  if [ ! -f "$BACKEND/.env" ]; then
    cp "$BACKEND/.env.example" "$BACKEND/.env"
    echo "Created backend/.env from .env.example."
    echo "Set TYPESAFE_API_KEY or OPENROUTER_API_KEY before production use."
  fi
}

ensure_dirs() {
  mkdir -p \
    "$BACKEND/uploads" \
    "$BACKEND/storage" \
    "$BACKEND/training_runs" \
    "$BACKEND/trained_models" \
    "$BACKEND/model" \
    "$BACKEND/modelscope_models" \
    "$BACKEND/pretrained" \
    "$BACKEND/external_models" \
    "$BACKEND/import_chunks" \
    "$BACKEND/import_progress"
}

build_frontend() {
  if command -v pnpm >/dev/null 2>&1; then
    (cd "$FRONTEND" && pnpm install --frozen-lockfile && pnpm run build)
  elif command -v npm >/dev/null 2>&1; then
    (cd "$FRONTEND" && npm install && npm run build)
  else
    echo "pnpm/npm not found. Install Node.js 22+ and pnpm first." >&2
    exit 1
  fi
}

run_migrations() {
  echo "Running database migrations..."
  (cd "$BACKEND" && PYTHONPATH=. "$VENV/bin/alembic" upgrade head)
}

cmd_setup() {
  ensure_env
  ensure_dirs
  echo "Installing application dependencies (no model download)..."
  "$PYTHON" "$ROOT/cli.py" setup --no-models
  build_frontend
  echo "Setup complete. Start with: ./deploy.sh start"
}

cmd_build() {
  ensure_env
  build_frontend
}

cmd_start() {
  require_venv
  ensure_env
  ensure_dirs

  if pid_running; then
    echo "Backend already running (PID $(cat "$PIDFILE"))."
    return 0
  fi

  if port_in_use; then
    echo "Port $PORT is already in use by another process." >&2
    echo "Stop it or set BACKEND_PORT to a free port." >&2
    exit 1
  fi

  if [ ! -d "$FRONTEND/dist" ]; then
    echo "Frontend build not found; building now..."
    build_frontend
  fi

  run_migrations

  echo "Starting backend on $HOST:$PORT..."
  (
    cd "$BACKEND"
    PYTHONPATH=. nohup "$VENV_PY" -m uvicorn app.main:app \
      --host "$HOST" \
      --port "$PORT" \
      --workers 1 \
      --proxy-headers \
      --forwarded-allow-ips='*' \
      --timeout-keep-alive 75 \
      >>"$LOGFILE" 2>&1 &
    echo $! >"$PIDFILE"
  )

  for _ in $(seq 1 60); do
    if health_check >/dev/null 2>&1; then
      echo "Started: $URL"
      echo "API docs: $URL/docs"
      echo "Log: $LOGFILE"
      return 0
    fi
    sleep 1
  done

  echo "Backend did not become healthy. Recent log:" >&2
  tail -n 60 "$LOGFILE" >&2 || true
  cmd_stop || true
  exit 1
}

cmd_stop() {
  local stopped=0
  if pid_running; then
    local pid
    pid="$(cat "$PIDFILE")"
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
      echo "Backend did not exit in 30s; sending SIGKILL."
      kill -9 "$pid" 2>/dev/null || true
    fi
    stopped=1
  fi
  rm -f "$PIDFILE"

  if port_in_use; then
    echo "Port $PORT is still occupied by a process not tracked by $PIDFILE." >&2
    echo "Inspect with: ss -lptn 'sport = :$PORT'" >&2
  fi

  if [ "$stopped" -eq 1 ]; then
    echo "Stopped."
  else
    echo "No running backend found."
  fi
}

cmd_status() {
  if pid_running; then
    echo "Backend PID: $(cat "$PIDFILE")"
    echo "Listening: $HOST:$PORT"
    if health_check >/dev/null 2>&1; then
      echo "Health: $(health_check)"
      echo "URL: $URL"
    else
      echo "Health: unavailable (see $LOGFILE)"
    fi
  else
    echo "Backend: stopped"
  fi
}

cmd_logs() {
  touch "$LOGFILE"
  tail -F "$LOGFILE"
}

cmd_doctor() {
  require_venv
  ensure_env
  local failures=0
  local warnings=0

  ok() { echo "  OK    $1"; }
  warn() { echo "  WARN  $1"; warnings=$((warnings + 1)); }
  fail() { echo "  FAIL  $1"; failures=$((failures + 1)); }

  echo "Runtime"
  local pyver
  pyver="$("$PYTHON" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))' 2>/dev/null || true)"
  if [ -n "$pyver" ] && "$PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)'; then
    ok "Python $pyver"
  else
    fail "Python >= 3.12 required (found: ${pyver:-none})"
  fi

  if command -v node >/dev/null 2>&1; then
    ok "Node $(node --version)"
  else
    warn "Node.js not found (needed to rebuild the UI)"
  fi

  if command -v ffmpeg >/dev/null 2>&1; then
    ok "ffmpeg $(ffmpeg -version 2>/dev/null | head -n 1 | cut -d' ' -f3)"
  else
    warn "ffmpeg not found (video keyframe extraction will fail)"
  fi

  echo "Python packages"
  if "$VENV_PY" -c 'import fastapi, sqlalchemy, alembic' >/dev/null 2>&1; then
    ok "fastapi / sqlalchemy / alembic"
  else
    fail "backend packages missing (run ./deploy.sh setup)"
  fi

  if "$VENV_PY" - <<'PY'
import torch

hip = getattr(torch.version, "hip", None)
print(f"      torch {torch.__version__} | hip={hip or '-'} | cuda={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"      device: {torch.cuda.get_device_name(0)}")
raise SystemExit(0)
PY
  then
    ok "torch import"
  else
    fail "torch failed to import"
  fi

  echo "Configuration"
  if [ -f "$BACKEND/.env" ]; then
    ok "backend/.env"
  else
    fail "backend/.env missing"
  fi

  local device
  device="$(cd "$BACKEND" && PYTHONPATH=. "$VENV_PY" -c 'from app.core.config import settings; print(settings.resolved_device)' 2>/dev/null || true)"
  if [ -n "$device" ]; then
    ok "resolved device: $device"
  else
    fail "could not resolve device (check backend/.env)"
  fi

  if [ "$device" = "cuda" ] && ! "$VENV_PY" -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)'; then
    fail "DEVICE=cuda but torch cannot see a GPU (install a matching torch build or set DEVICE=)"
  fi

  echo "Database"
  if (cd "$BACKEND" && PYTHONPATH=. "$VENV_PY" - <<'PY'
from sqlalchemy import text

from app.core.database import engine

with engine.connect() as conn:
    conn.execute(text("SELECT 1"))
PY
  ); then
    ok "connection and SELECT 1"
  else
    fail "database connection failed"
  fi

  local current head
  current="$(cd "$BACKEND" && PYTHONPATH=. "$VENV/bin/alembic" current 2>/dev/null | tail -n 1 || true)"
  head="$(cd "$BACKEND" && PYTHONPATH=. "$VENV/bin/alembic" heads 2>/dev/null | awk '{print $1}' | tail -n 1 || true)"
  if [ -n "$current" ] && [ -n "$head" ] && [ "${current%% *}" = "$head" ]; then
    ok "migrations at head ($head)"
  else
    warn "migrations not at head (current: ${current:-none}, head: ${head:-unknown})"
  fi

  echo "Storage"
  for dir in uploads storage training_runs trained_models model; do
    if mkdir -p "$BACKEND/$dir" 2>/dev/null && [ -w "$BACKEND/$dir" ]; then
      ok "$dir writable"
    else
      fail "$dir is not writable"
    fi
  done

  local avail
  avail="$(df -Pk "$ROOT" | awk 'NR==2 {printf "%.1f", $4/1024/1024}')"
  if awk "BEGIN {exit !($avail >= 5)}"; then
    ok "disk free ${avail} GiB"
  else
    warn "disk free ${avail} GiB (< 5 GiB)"
  fi

  echo "Network"
  if ! port_in_use; then
    ok "port $PORT free"
  elif pid_running; then
    ok "port $PORT used by this deployment (PID $(cat "$PIDFILE"))"
  else
    fail "port $PORT already in use"
  fi

  echo
  if [ "$failures" -gt 0 ]; then
    echo "Doctor found $failures failure(s) and $warnings warning(s)."
    exit 1
  fi
  echo "Doctor passed with $warnings warning(s)."
}

cmd_backup() {
  require_venv
  local stamp dest db_url
  stamp="$(date +%Y%m%d-%H%M%S)"
  dest="${BACKUP_DIR:-$ROOT/backups}/$stamp"
  mkdir -p "$dest"

  echo "Backing up to $dest"
  db_url="$(cd "$BACKEND" && PYTHONPATH=. "$VENV_PY" -c 'from app.core.config import settings; print(settings.resolved_database_url)')"

  case "$db_url" in
    postgresql*)
      if ! command -v pg_dump >/dev/null 2>&1; then
        echo "pg_dump not found; install postgresql-client." >&2
        exit 1
      fi
      # SQLAlchemy driver suffix is not understood by libpq.
      local libpq_url
      libpq_url="$(printf '%s' "$db_url" | sed 's#^postgresql+psycopg2://#postgresql://#')"
      pg_dump --dbname="$libpq_url" \
        --format=custom --file="$dest/db.dump"
      echo "  database -> db.dump"
      ;;
    sqlite*)
      local db_path="${db_url#sqlite:///}"
      if [ -f "$db_path" ]; then
        cp "$db_path" "$dest/db.sqlite"
        echo "  database -> db.sqlite"
      else
        echo "  database file not found: $db_path" >&2
      fi
      ;;
    *)
      echo "  unsupported DATABASE_URL for backup: $db_url" >&2
      ;;
  esac

  local dirs="${BACKUP_DIRS:-uploads storage}"
  for dir in $dirs; do
    if [ -d "$BACKEND/$dir" ]; then
      tar -czf "$dest/${dir//\//_}.tar.gz" -C "$BACKEND" "$dir"
      echo "  $dir -> ${dir//\//_}.tar.gz"
    fi
  done

  {
    echo "created_at=$stamp"
    echo "database_url=<redacted>"
    echo "dirs=$dirs"
    echo "git_revision=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  } >"$dest/manifest.txt"

  echo "Backup complete."
}

cmd_upgrade() {
  require_venv
  ensure_env
  ensure_dirs

  echo "Installing backend dependencies..."
  (cd "$BACKEND" && "$VENV_PY" -m pip install -r requirements.txt)

  run_migrations
  build_frontend

  if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet chaoxi-foundry 2>/dev/null; then
    if [ "$(id -u)" -eq 0 ]; then
      echo "Restarting systemd service..."
      systemctl restart chaoxi-foundry
    else
      echo "systemd service is active. Finish with: sudo systemctl restart chaoxi-foundry"
    fi
  else
    echo "Restarting backend..."
    cmd_stop
    cmd_start
  fi
}

case "${1:-}" in
  setup) cmd_setup ;;
  build) cmd_build ;;
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart) cmd_stop; cmd_start ;;
  status) cmd_status ;;
  logs) cmd_logs ;;
  doctor) cmd_doctor ;;
  backup) cmd_backup ;;
  upgrade) cmd_upgrade ;;
  -h|--help|help|"") usage ;;
  *) echo "Unknown command: $1" >&2; usage; exit 1 ;;
esac
