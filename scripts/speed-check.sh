#!/bin/bash
TARGET_MS=11.94
ACCEPT_MIN_PERCENT=70
CACHE_LIMIT_MB=20000
START_LIMIT_MB=5000
WATCH_LIMIT_MB=45000
cd "$(dirname "$0")/.." || exit 1

GENERATE=/home/user/target/local-llm/release/generate
LOG=/home/user/speed
LOG2=/home/user/speed2
LOG3=/home/user/speed3
QUESTION="Reply with one word: what is the capital of France?"
COUNT_QUESTION="Count from 1 to 50, separated by commas."
PROSE_QUESTION="Explain in about 150 words why the sky is blue."
ANSWER_MIN_TOKENS=11
PROSE_MIN_TOKENS=60
PROSE_TARGET_MS=15.00
STOP_TARGET_MS=3.42

fail() {
  echo "speed FAILED: $1"
  exit 1
}

ms_per_token_from() {
  awk -v first_token=10 -v min_last="$2" '
    $1 == "answer" && $2 == "token" {
      if ($3 == first_token) { first_seconds = $5 }
      last_token = $3
      last_seconds = $5
    }
    END {
      if (first_seconds != "" && last_token >= min_last) {
        printf "%.2f", (last_seconds - first_seconds) / (last_token - first_token) * 1000
      }
    }
  ' "$1"
}

for name in serve generate check_model; do
  if pgrep -x "$name" > /dev/null; then
    fail "$name is running"
  fi
done

start_cache_mb=$(free -m | awk '/^Mem:/ {print $6}')
if [ "$start_cache_mb" -ge "$START_LIMIT_MB" ]; then
  fail "buff/cache is $start_cache_mb MB, drop it first"
fi

rm -f "$LOG.watch"
bash scripts/watch-cache.sh "$WATCH_LIMIT_MB" "$LOG" "$GENERATE" "$QUESTION"
generate_status=$?
if [ "$generate_status" -ne 0 ]; then
  fail "generate exited $generate_status"
fi

answer=$(cat "$LOG.out")
if [ "$answer" != "Paris" ]; then
  echo "answer FAILED: $answer"
  exit 1
fi
echo "answer ok"

ms_per_question_token=$(awk -v first_token=8 -v last_token=32 -v total=35 '
  $4 == first_token && $6 == total { first_seconds = $8 }
  $4 == last_token && $6 == total { last_seconds = $8 }
  END {
    if (first_seconds != "" && last_seconds != "") {
      printf "%.2f", (last_seconds - first_seconds) / (last_token - first_token) * 1000
    }
  }
' "$LOG.err")
if [ -z "$ms_per_question_token" ]; then
  fail "no reading line for 8 or 32 of 35 tokens in $LOG.err"
fi
echo "ms per question token: $ms_per_question_token"

rm -f "$LOG2.watch"
bash scripts/watch-cache.sh "$WATCH_LIMIT_MB" "$LOG2" "$GENERATE" "$COUNT_QUESTION"
count_status=$?
if [ "$count_status" -ne 0 ]; then
  fail "generate exited $count_status on the count question"
fi
if [ "$(head -c 7 "$LOG2.out")" != "1, 2, 3" ]; then
  echo "answer 2 FAILED: $(cat "$LOG2.out")"
  exit 1
fi
echo "answer 2 ok"

ms_per_answer_token=$(ms_per_token_from "$LOG2.err" "$ANSWER_MIN_TOKENS")
if [ -z "$ms_per_answer_token" ]; then
  fail "no answer token line for 10 in $LOG2.err"
fi
echo "ms per answer token: $ms_per_answer_token"

draft_accepted=$(awk '$1 == "drafts:" && $4 > 0 { printf "%d", $2 * 100 / $4 }' "$LOG2.err")
if [ -z "$draft_accepted" ]; then
  fail "no drafts line in $LOG2.err"
fi
echo "draft accepted: $draft_accepted%"
if [ "$draft_accepted" -lt "$ACCEPT_MIN_PERCENT" ]; then
  fail "draft accepted $draft_accepted%, the minimum is $ACCEPT_MIN_PERCENT"
fi

rm -f "$LOG3.watch"
bash scripts/watch-cache.sh "$WATCH_LIMIT_MB" "$LOG3" "$GENERATE" "$PROSE_QUESTION"
prose_status=$?
if [ "$prose_status" -ne 0 ]; then
  fail "generate exited $prose_status on the prose question"
fi

ms_per_prose_token=$(ms_per_token_from "$LOG3.err" "$PROSE_MIN_TOKENS")
if [ -z "$ms_per_prose_token" ]; then
  fail "the prose answer in $LOG3.err ends before token $PROSE_MIN_TOKENS"
fi
echo "ms per prose token: $ms_per_prose_token"

prose_accepted=$(awk '$1 == "drafts:" && $4 > 0 { printf "%d", $2 * 100 / $4 }' "$LOG3.err")
if [ -z "$prose_accepted" ]; then
  fail "no drafts line in $LOG3.err"
fi
echo "prose draft accepted: $prose_accepted%"

if awk -v got="$ms_per_prose_token" -v target="$STOP_TARGET_MS" 'BEGIN { exit !(got <= target) }'; then
  echo "stop target $STOP_TARGET_MS ms: reached"
else
  echo "stop target $STOP_TARGET_MS ms: not reached"
fi

highest_cache_mb=$(awk '$2 == "buff/cache" && $3 > max { max = $3 } END { print max + 0 }' "$LOG.watch" "$LOG2.watch" "$LOG3.watch")
echo "highest buff/cache: $highest_cache_mb MB"

if awk -v got="$ms_per_answer_token" -v target="$TARGET_MS" 'BEGIN { exit !(got > target) }'; then
  fail "$ms_per_answer_token ms per answer token, the target is $TARGET_MS"
fi
if awk -v got="$ms_per_prose_token" -v target="$PROSE_TARGET_MS" 'BEGIN { exit !(got > target) }'; then
  fail "$ms_per_prose_token ms per prose token, the target is $PROSE_TARGET_MS"
fi
if [ "$highest_cache_mb" -ge "$CACHE_LIMIT_MB" ]; then
  fail "buff/cache reached $highest_cache_mb MB, the limit is $CACHE_LIMIT_MB"
fi
echo "speed ok"
