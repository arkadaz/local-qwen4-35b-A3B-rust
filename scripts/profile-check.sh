#!/bin/bash
LIMIT_FACTOR=1.10
WATCH_LIMIT_MB=45000
COUNT_QUESTION="Count from 1 to 50, separated by commas."
PROFILE=/home/user/target/local-llm/release/profile
LOG=/home/user/profile
cd "$(dirname "$0")/.." || exit 1

fail() {
  echo "profile FAILED: $1"
  exit 1
}

speed_output=$(bash scripts/speed-check.sh)
speed_status=$?
echo "$speed_output"
if [ "$speed_status" -ne 0 ]; then
  fail "speed-check did not pass"
fi
speed_ms=$(echo "$speed_output" | awk '$1 == "ms" && $2 == "per" && $3 == "answer" { print $5 }')
if [ -z "$speed_ms" ]; then
  fail "no ms per answer token line from speed-check"
fi

rm -f "$LOG.watch"
bash scripts/watch-cache.sh "$WATCH_LIMIT_MB" "$LOG" "$PROFILE" "$COUNT_QUESTION"
profile_status=$?
if [ "$profile_status" -ne 0 ]; then
  fail "profile exited $profile_status on the count question"
fi
if ! cmp -s "$LOG.out" /home/user/v16-count-before.txt; then
  fail "the answer is not /home/user/v16-count-before.txt"
fi

totals=$(awk '$1 == "total" && $4 == "100.0" { count++ } END { print count + 0 }' "$LOG.err")
if [ "$totals" -ne 2 ]; then
  fail "$totals tables end with a total of 100.0, expected 2"
fi

profile_ms=$(awk '$1 == "ms" && $2 == "per" && $3 == "answer" && $5 ~ /^[0-9.]+$/ { print $5 }' "$LOG.err")
if [ -z "$profile_ms" ]; then
  fail "no ms per answer token line in $LOG.err"
fi
if ! awk -v got="$profile_ms" -v base="$speed_ms" -v factor="$LIMIT_FACTOR" 'BEGIN { exit !(got <= base * factor) }'; then
  fail "$profile_ms ms per answer token is over $LIMIT_FACTOR times speed-check's $speed_ms"
fi
echo "ms per answer token: speed-check $speed_ms, profile $profile_ms"
echo "profile ok"
