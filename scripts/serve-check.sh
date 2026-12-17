#!/bin/bash
mode=$1
case "$mode" in
  quick|full) ;;
  *) echo "usage: bash scripts/serve-check.sh quick|full"; exit 2 ;;
esac
cd "$(dirname "$0")/.." || exit 1

SERVE=/home/user/target/local-llm/release/serve
LOG=/home/user/serve
FRANCE='{"messages":[{"role":"user","content":"Reply with one word: what is the capital of France?"}],"max_tokens":1}'
COUNT_STREAM='{"messages":[{"role":"user","content":"Count from 1 to 50, separated by commas."}],"stream":true}'
export LOCAL_LLM_STEPS=${LOCAL_LLM_STEPS:-stage_rows,stage_overlap,attention,delta,dense,expert_tiles,mix}
export LOCAL_LLM_TEMPERATURE=0
export LOCAL_LLM_PREFIX_CACHE=""
export LOCAL_LLM_SESSION_CACHE=""
BUSY_PID=""
WATCH_PID=""
FIRST_CURL=""
SECOND_CURL=""

fail() {
  echo "$1 FAILED: $2"
  exit 1
}

stop_started() {
  if [ -n "$WATCH_PID" ]; then
    for pid in $(pgrep -x -P "$WATCH_PID" serve); do
      kill "$pid" 2>/dev/null
    done
    kill "$WATCH_PID" 2>/dev/null
  fi
  [ -n "$BUSY_PID" ] && kill "$BUSY_PID" 2>/dev/null
  [ -n "$FIRST_CURL" ] && kill "$FIRST_CURL" 2>/dev/null
  [ -n "$SECOND_CURL" ] && kill "$SECOND_CURL" 2>/dev/null
}
trap stop_started EXIT

is_listening() {
  ss -ltn | grep -q ':8000 '
}

step_busy() {
  python3 -m http.server 8000 --bind 127.0.0.1 > /dev/null 2>&1 &
  BUSY_PID=$!
  for _ in $(seq 20); do
    is_listening && break
    sleep 0.5
  done
  is_listening || fail busy "python did not listen on port 8000"
  "$SERVE" > "$LOG.busy.out" 2> "$LOG.busy.err"
  status=$?
  kill "$BUSY_PID" 2>/dev/null
  BUSY_PID=""
  [ "$status" -eq 101 ] || fail busy "exit $status, want 101"
  grep -q 'Address already in use' "$LOG.busy.err" || fail busy "no Address already in use on stderr"
  echo "busy ok"
}

step_start() {
  rm -f "$LOG.watch" "$LOG.err"
  bash scripts/watch-cache.sh 45000 "$LOG" "$SERVE" &
  WATCH_PID=$!
  for _ in $(seq 300); do
    if grep -q 'ready: http://127.0.0.1:8000/v1' "$LOG.err" 2>/dev/null; then
      echo "start ok"
      return 0
    fi
    if ! jobs -rp | grep -qx "$WATCH_PID"; then
      fail start "the server stopped before it was ready, see $LOG.err"
    fi
    sleep 1
  done
  fail start "no ready line in $LOG.err after 300 s"
}

step_local() {
  listening=$(ss -ltn | awk '$4 ~ /:8000$/ {print $4}')
  [ "$listening" = "127.0.0.1:8000" ] || fail local "listening on: $listening"
  echo "local ok"
}

step_models() {
  body=$(curl -s -m 10 http://127.0.0.1:8000/v1/models)
  printf '%s' "$body" | grep -q 'qwen4-35b-a3b-ours' || fail models "127.0.0.1 answered: $body"
  if ! command -v curl.exe > /dev/null 2>&1; then
    echo "models (windows) not checked: curl.exe not found"
  else
    windows=$(curl.exe -s -m 10 http://localhost:8000/v1/models)
    printf '%s' "$windows" | grep -q 'qwen4-35b-a3b-ours' || fail models "windows answered: $windows"
  fi
  echo "models ok"
}

step_health() {
  code=$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health)
  [ "$code" = 200 ] || fail health "status $code, want 200"
  echo "health ok"
}

step_refuse() {
  reply=$(curl -s -m 10 -w '\n%{http_code}' -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"critic","content":"x"}]}' http://127.0.0.1:8000/v1/chat/completions)
  code=$(printf '%s' "$reply" | tail -n 1)
  [ "$code" = 400 ] || fail refuse "status $code, want 400"
  printf '%s' "$reply" | grep -q 'role critic is not supported' || fail refuse "wrong reason: $reply"
  echo "refuse ok"
}

step_paris() {
  reply=$(curl -s -m 1200 -H 'Content-Type: application/json' -d "$FRANCE" \
    http://127.0.0.1:8000/v1/chat/completions)
  for want in '"content":"Paris"' '"finish_reason":"length"' '"prompt_tokens":35' \
    '"completion_tokens":1' '"total_tokens":36'; do
    printf '%s' "$reply" | grep -qF "$want" || fail paris "missing $want in: $reply"
  done
  echo "paris ok"
}

step_memory() {
  conversation='{"messages":[{"role":"user","content":"My name is Ann."},{"role":"assistant","content":"Nice to meet you, Ann."},{"role":"user","content":"What is my name? Reply with one word."}],"stream":true,"max_tokens":6}'
  curl -N -s -m 1500 -H 'Content-Type: application/json' -d "$conversation" \
    http://127.0.0.1:8000/v1/chat/completions > "$LOG.memory"
  data=$(grep '^data: ' "$LOG.memory")
  first=$(printf '%s\n' "$data" | head -n 1)
  last=$(printf '%s\n' "$data" | tail -n 1)
  pieces=$(printf '%s\n' "$data" | grep -o '"content":"[^"]*"' | sed 's/^"content":"//; s/"$//' | tr -d '\n')
  printf '%s' "$first" | grep -q '"role":"assistant"' || fail memory "the first chunk is not the role: $first"
  printf '%s' "$pieces" | grep -q 'Ann' || fail memory "the answer does not hold Ann: $pieces"
  [ "$last" = 'data: [DONE]' ] || fail memory "the last line is $last"
  echo "memory ok"
}

reading_count() {
  grep -c 'reading the question: [0-9]* of 35 tokens' "$LOG.err"
}

wait_for_new_reading() {
  before=$1
  now=$before
  for _ in $(seq 60); do
    now=$(reading_count)
    [ "$now" -gt "$before" ] && break
    sleep 1
  done
  [ "$now" -gt "$before" ] || fail leave "no new reading line within 60 s"
}

wait_for_line() {
  for _ in $(seq 120); do
    grep -q "$2" "$1" 2>/dev/null && return 0
    sleep 0.5
  done
  return 1
}

step_leave() {
  curl -N -s -m 1200 -H 'Content-Type: application/json' -d "$COUNT_STREAM" \
    http://127.0.0.1:8000/v1/chat/completions > "$LOG.leave" 2>/dev/null &
  FIRST_CURL=$!
  wait_for_line "$LOG.leave" '^data: {' || fail leave "no data line within 60 s"
  kill "$FIRST_CURL" 2>/dev/null
  wait "$FIRST_CURL" 2>/dev/null
  FIRST_CURL=""
  wait_for_line "$LOG.err" 'the client left' || fail leave "no the client left line in $LOG.err"
  before=$(reading_count)
  curl -s -m 1200 -H 'Content-Type: application/json' -d "$FRANCE" \
    http://127.0.0.1:8000/v1/chat/completions > /dev/null 2>&1 &
  SECOND_CURL=$!
  wait_for_new_reading "$before"
  kill "$SECOND_CURL" 2>/dev/null
  wait "$SECOND_CURL" 2>/dev/null
  SECOND_CURL=""
  echo "leave ok"
}

[ -x "$SERVE" ] || fail build "$SERVE is missing, build it: cargo oxide build --arch sm_120a -- --release --bin serve"
busy=$(bash scripts/card-is-free.sh) || fail card "$busy"
step_busy
step_start
step_local
step_models
step_health
step_refuse
echo "quick ok"
if [ "$mode" = full ]; then
  step_paris
  step_memory
  step_leave
  echo "full ok"
fi
