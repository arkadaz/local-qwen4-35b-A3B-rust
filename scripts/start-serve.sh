#!/usr/bin/env bash
# Run the local-llm OpenAI-compatible server in the foreground, streaming logs.
# Usage: bash scripts/start-serve.sh [start|stop|status]
#   start (default): hold this terminal, show logs live (also appended to
#                    /home/user/serve.log). Press Ctrl+C to stop.
#   status:          print health + PID.
#   stop:            stop the running server by its exact PID (from another terminal).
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
STEPS=${LOCAL_LLM_STEPS:-stage_rows,stage_overlap,attention,delta,dense,expert_tiles,mix}
export LOCAL_LLM_TEMPERATURE=${LOCAL_LLM_TEMPERATURE:-0.7}
export LOCAL_LLM_PRESENCE_PENALTY=${LOCAL_LLM_PRESENCE_PENALTY:-0.5}
URL=http://127.0.0.1:8000
HEALTH="$URL/health"

is_serve_pid() {
  local pid=$1
  [ -n "$pid" ] && [ -r "/proc/$pid/cmdline" ] &&
    tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q "serve"
}

running_pid() {
  local pid
  if [ -f "$PID_FILE" ]; then
    pid=$(cat "$PID_FILE" 2>/dev/null || true)
    if is_serve_pid "$pid" && kill -0 "$pid" 2>/dev/null; then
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
  if pid=$(running_pid); then
    echo "serve already running (PID $pid) at $URL/v1"
    echo "stop it first: bash ${BASH_SOURCE[0]} stop"
    return 0
  fi
  if is_healthy; then
    echo "a server is already answering at $URL (not tracked in $PID_FILE)" >&2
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
  echo "starting serve (steps=$STEPS)"
  echo "logs: this terminal + $LOG — press Ctrl+C to stop"
  LOCAL_LLM_STEPS="$STEPS" "$BIN" > >(tee -a "$LOG") 2>&1 &
  pid=$!
  echo "$pid" > "$PID_FILE"
  trap 'kill "$pid" 2>/dev/null || true' INT TERM
  wait "$pid"
  local status=$?
  rm -f "$PID_FILE"
  exit "$status"
}

stop_server() {
  local pid
  if ! pid=$(running_pid); then
    if is_healthy; then
      echo "serve is answering at $URL but $PID_FILE is missing; stop it by its exact PID" >&2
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
  *) echo "usage: bash scripts/start-serve.sh [start|stop|status]" >&2; exit 2 ;;
esac
