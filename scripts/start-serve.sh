#!/usr/bin/env bash
# Start (or stop/check) the local-llm OpenAI-compatible server in WSL2.
# Usage: bash scripts/start-serve.sh [start|stop|status|restart]
set -euo pipefail

# If this script is run from Windows Git Bash / MSYS, hand off to WSL.
if ! grep -qi microsoft /proc/version 2>/dev/null; then
  if command -v wsl.exe >/dev/null 2>&1 && command -v cygpath >/dev/null 2>&1; then
    win=$(cygpath -m "${BASH_SOURCE[0]}")
    drive=$(printf '%s' "${win:0:1}" | tr '[:upper:]' '[:lower:]')
    exec wsl.exe -d Ubuntu-24.04 -- bash "/mnt/${drive}${win:3}" "$@"
  fi
  echo "run this inside WSL (Ubuntu-24.04)" >&2
  exit 1
fi

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BIN=${LOCAL_LLM_SERVE_BIN:-/home/user/target/local-llm/release/serve}
LOG=${LOCAL_LLM_SERVE_LOG:-/home/user/serve.log}
PID_FILE=${LOCAL_LLM_SERVE_PID:-/home/user/serve.pid}
STEPS=${LOCAL_LLM_STEPS:-stage_rows,attention,delta,dense,expert_tiles}
URL=http://127.0.0.1:8000
HEALTH="$URL/health"

running_pid() {
  if [ -f "$PID_FILE" ]; then
    local pid
    pid=$(cat "$PID_FILE" 2>/dev/null || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      printf '%s' "$pid"
      return 0
    fi
  fi
  return 1
}

is_healthy() {
  curl -sf -m 3 "$HEALTH" >/dev/null 2>&1
}

start_server() {
  local pid
  if pid=$(running_pid) && is_healthy; then
    echo "serve already running (PID $pid) at $URL/v1"
    return 0
  fi
  if curl -sf -m 2 "$HEALTH" >/dev/null 2>&1; then
    echo "something is already serving at $URL (not tracked in $PID_FILE)" >&2
    return 1
  fi
  if [ ! -x "$BIN" ]; then
    echo "building release serve..."
    if [ -f "$HOME/.cargo/env" ]; then
      # shellcheck source=/dev/null
      source "$HOME/.cargo/env"
    fi
    (cd "$REPO_DIR" && cargo oxide build --arch sm_120a -- --release --bin serve)
  fi
  touch "$LOG"
  echo "starting serve (steps=$STEPS, log=$LOG)"
  setsid nohup env LOCAL_LLM_STEPS="$STEPS" "$BIN" >> "$LOG" 2>&1 < /dev/null &
  pid=$!
  echo "$pid" > "$PID_FILE"
  for _ in $(seq 1 240); do
    if is_healthy; then
      echo "ready: $URL/v1 (PID $pid, log $LOG)"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "serve stopped before it was ready; last log lines:" >&2
      tail -n 20 "$LOG" >&2
      rm -f "$PID_FILE"
      return 1
    fi
    sleep 1
  done
  echo "serve did not become healthy within 240 s; last log lines:" >&2
  tail -n 20 "$LOG" >&2
  return 1
}

stop_server() {
  local pid
  if ! pid=$(running_pid); then
    if curl -sf -m 2 "$HEALTH" >/dev/null 2>&1; then
      echo "serve is running at $URL but $PID_FILE is missing; stop it by its exact PID" >&2
      return 1
    fi
    echo "serve is not running"
    rm -f "$PID_FILE"
    return 0
  fi
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 30); do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$PID_FILE"
      echo "stopped serve (PID $pid)"
      return 0
    fi
    sleep 1
  done
  echo "serve (PID $pid) did not stop after 30 s" >&2
  return 1
}

status_server() {
  local pid
  if pid=$(running_pid) && is_healthy; then
    echo "healthy: $URL/v1 (PID $pid, log $LOG)"
    curl -sf -m 3 "$HEALTH"
    echo
  elif is_healthy; then
    echo "healthy at $URL/v1 (PID not tracked in $PID_FILE)"
  else
    echo "not running"
    return 1
  fi
}

case "${1:-start}" in
  start) start_server ;;
  stop) stop_server ;;
  status) status_server ;;
  restart) stop_server && start_server ;;
  *) echo "usage: bash scripts/start-serve.sh [start|stop|status|restart]" >&2; exit 2 ;;
esac
