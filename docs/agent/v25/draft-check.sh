#!/bin/bash
step=$1
cd "$(dirname "$0")/../../.." || exit 1

GENERATE=/home/user/target/local-llm/release/generate
SERVE=/home/user/target/local-llm/release/serve
FOLDER=/home/user/v25
COUNT_QUESTION="Count from 1 to 50, separated by commas."
COUNT_ANSWER=/home/user/v16-count-before.txt
FRANCE='{"messages":[{"role":"user","content":"Reply with one word: what is the capital of France?"}],"max_tokens":1}'
COUNT_REQUEST='{"messages":[{"role":"user","content":"Count from 1 to 50, separated by commas."}]}'
WATCH_LIMIT_MB=45000
START_LIMIT_MB=5000
BUSY_PID=""
WATCH_PID=""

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
  if [ -n "$BUSY_PID" ]; then
    kill "$BUSY_PID" 2>/dev/null
  fi
}
trap stop_started EXIT

is_listening() {
  ss -ltn | grep -q ':8000 '
}

need_idle() {
  for name in serve generate profile check_model; do
    if pgrep -x "$name" > /dev/null; then
      fail "$1" "$name is running"
    fi
  done
}

need_cold_cache() {
  cache_mb=$(free -m | awk '/^Mem:/ {print $6}')
  if [ "$cache_mb" -ge "$START_LIMIT_MB" ]; then
    fail "$1" "buff/cache is $cache_mb MB, drop it first"
  fi
}

step_tests() {
  cargo fmt --check || fail tests "cargo fmt --check"
  cargo clippy --all-targets -- -D warnings || fail tests "cargo clippy"
  cargo clean -p local-llm || fail tests "cargo clean"
  cargo oxide test --arch sm_120a -- --no-fail-fast > "$FOLDER/tests.out" 2>&1
  status=$?
  results=$(grep -E '^test result' "$FOLDER/tests.out")
  total=$(printf '%s\n' "$results" | grep -c .)
  bad=$(printf '%s\n' "$results" | grep -c -v ' 0 failed')
  if [ "$total" -eq 0 ]; then
    fail tests "no test result line, see $FOLDER/tests.out"
  fi
  if [ "$bad" -ne 0 ] || [ "$status" -ne 0 ]; then
    fail tests "$bad test binaries with failures, exit $status, see $FOLDER/tests.out"
  fi
  echo "tests ok: $total test binaries, 0 failed"
}

refused() {
  label=$1
  program=$2
  want=$3
  shift 3
  timeout 20 "$program" "$@" > "$FOLDER/refuse.out" 2> "$FOLDER/refuse.err"
  status=$?
  if [ "$status" -ne 1 ]; then
    fail refuse "$label: exit $status, want 1"
  fi
  if ! grep -qF -- "$want" "$FOLDER/refuse.err"; then
    fail refuse "$label: stderr is: $(cat "$FOLDER/refuse.err")"
  fi
  if grep -qE 'reading the question|opening the model|ready:' "$FOLDER/refuse.err"; then
    fail refuse "$label: the model was opened"
  fi
}

step_refuse() {
  refused "generate --draft 8" "$GENERATE" '--draft must be a whole number from 0 to 7, got "8"' --draft 8 hi
  refused "generate --draft -1" "$GENERATE" 'got "-1"' --draft -1 hi
  refused "generate --draft 2.5" "$GENERATE" 'got "2.5"' --draft 2.5 hi
  refused "generate --draft two" "$GENERATE" 'got "two"' --draft two hi
  refused "generate --draft" "$GENERATE" 'got ""' --draft
  refused "generate --draft 3" "$GENERATE" 'usage: generate' --draft 3
  refused "generate with no word" "$GENERATE" 'usage: generate'
  if is_listening; then
    fail refuse "port 8000 is in use"
  fi
  python3 -m http.server 8000 --bind 127.0.0.1 > /dev/null 2>&1 &
  BUSY_PID=$!
  for _ in $(seq 20); do
    is_listening && break
    sleep 0.5
  done
  is_listening || fail refuse "python did not listen on port 8000"
  refused "serve --draft 9" "$SERVE" 'got "9"' --draft 9
  refused "serve --draft" "$SERVE" 'got ""' --draft
  refused "serve hello" "$SERVE" 'usage: serve' hello
  refused "serve --draft 3 hello" "$SERVE" 'usage: serve' --draft 3 hello
  refused "serve --draft=3" "$SERVE" 'usage: serve' --draft=3
  kill "$BUSY_PID" 2>/dev/null
  BUSY_PID=""
  echo "refuse ok"
}

step_generate() {
  drafts=$1
  case "$drafts" in
    0|3|7) ;;
    *) fail generate "the number is 0, 3 or 7, got '$drafts'" ;;
  esac
  need_idle generate
  need_cold_cache generate
  log="$FOLDER/generate-$drafts"
  rm -f "$log.watch"
  bash scripts/watch-cache.sh "$WATCH_LIMIT_MB" "$log" "$GENERATE" --draft "$drafts" "$COUNT_QUESTION"
  status=$?
  if [ "$status" -ne 0 ]; then
    fail generate "--draft $drafts exited $status, see $log.err"
  fi
  cmp "$COUNT_ANSWER" "$log.out" || fail generate "--draft $drafts: the answer is not v16's text"
  counts=$(awk '$1 == "drafts:" { print $2, $4 }' "$log.err")
  if [ -z "$counts" ]; then
    fail generate "no drafts line in $log.err"
  fi
  read -r accepted drafted <<< "$counts"
  if [ "$accepted" -gt "$drafted" ]; then
    fail generate "--draft $drafts accepted $accepted of $drafted"
  fi
  if [ "$drafts" -eq 0 ]; then
    if [ "$drafted" -ne 0 ]; then
      fail generate "--draft 0 drafted $drafted, want 0"
    fi
  else
    if [ "$drafted" -le 0 ] || [ $((drafted % drafts)) -ne 0 ]; then
      fail generate "--draft $drafts drafted $drafted, want a positive multiple of $drafts"
    fi
  fi
  ms_per_answer_token=$(awk -v first_token=10 '
    $1 == "answer" && $2 == "token" {
      if ($3 == first_token) { first_seconds = $5 }
      last_token = $3
      last_seconds = $5
    }
    END {
      if (first_seconds != "" && last_token > first_token) {
        printf "%.2f", (last_seconds - first_seconds) / (last_token - first_token) * 1000
      }
    }
  ' "$log.err")
  echo "generate --draft $drafts ok: drafts $accepted of $drafted, ${ms_per_answer_token:-no figure} ms per answer token (the count answer is a list, not a basis for choosing N)"
}

step_serve() {
  need_idle serve
  need_cold_cache serve
  if is_listening; then
    fail serve "port 8000 is in use"
  fi
  log="$FOLDER/serve"
  rm -f "$log.watch" "$log.err"
  bash scripts/watch-cache.sh "$WATCH_LIMIT_MB" "$log" "$SERVE" --draft 3 &
  WATCH_PID=$!
  ready=no
  for _ in $(seq 300); do
    if grep -q 'ready: http://127.0.0.1:8000/v1' "$log.err" 2>/dev/null; then
      ready=yes
      break
    fi
    if ! jobs -rp | grep -qx "$WATCH_PID"; then
      fail serve "the server stopped before it was ready, see $log.err"
    fi
    sleep 1
  done
  if [ "$ready" != yes ]; then
    fail serve "no ready line in $log.err after 300 s"
  fi
  reply=$(curl -s -m 600 -H 'Content-Type: application/json' -d "$FRANCE" http://127.0.0.1:8000/v1/chat/completions)
  if ! printf '%s' "$reply" | grep -qF '"content":"Paris"'; then
    fail serve "the France question answered: $reply"
  fi
  reply=$(curl -s -m 600 -H 'Content-Type: application/json' -d "$COUNT_REQUEST" http://127.0.0.1:8000/v1/chat/completions)
  text=$(printf '%s' "$reply" | sed 's/.*"content":"\([^"]*\)".*/\1/')
  if [ "$text" != "$(cat "$COUNT_ANSWER")" ]; then
    fail serve "the count answer is not v16's text: $text"
  fi
  stop_started
  WATCH_PID=""
  sleep 3
  if is_listening; then
    fail serve "port 8000 is still in use after the server was stopped"
  fi
  echo "serve --draft 3 ok"
}

mkdir -p "$FOLDER" || exit 1
case "$step" in
  tests) step_tests ;;
  refuse) step_refuse ;;
  generate) step_generate "$2" ;;
  serve) step_serve ;;
  *)
    echo "usage: bash docs/agent/v25/draft-check.sh tests | refuse | generate 0|3|7 | serve"
    exit 2
    ;;
esac
