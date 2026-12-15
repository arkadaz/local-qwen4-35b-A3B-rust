#!/bin/bash
mode=$1
cd "$(dirname "$0")/../../.." || exit 1

FOLDER=/home/user/v26
BIN=/home/user/target/local-llm/release
FIGURES=$FOLDER/figures.txt
COUNT_QUESTION="Count from 1 to 50, separated by commas."
COUNT_ANSWER=/home/user/v16-count-before.txt
PROSE_QUESTION=$(sed -n 's/^PROSE_QUESTION="\(.*\)"$/\1/p' scripts/speed-check.sh)
KEEP_PERCENT=2
MIN_MATCHES=78
MAX_KL=0.195
WATCH_LIMIT_MB=45000
START_LIMIT_MB=5000

fail() {
  echo "$1 FAILED: $2"
  exit 1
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

label_of() {
  echo "$1" | tr ',' '+'
}

steps_tests() {
  mkdir -p "$FOLDER"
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

steps_run() {
  steps=$1
  if [ -z "$steps" ]; then
    fail run "usage: measure.sh run <steps>, for example none, all or stage_rows,attention"
  fi
  mkdir -p "$FOLDER"
  need_idle run
  need_cold_cache run
  label=$(label_of "$steps")
  number=1
  while grep -q "^$steps run $number:" "$FIGURES" 2> /dev/null; do
    number=$((number + 1))
  done
  load=$(cut -d' ' -f1 /proc/loadavg)
  LOCAL_LLM_STEPS=$steps bash scripts/speed-check.sh > "$FOLDER/s-$label-$number.out" 2>&1
  status=$?
  cp /home/user/speed.out "$FOLDER/s-$label-$number.paris" 2> /dev/null
  cp /home/user/speed2.out "$FOLDER/s-$label-$number.count" 2> /dev/null
  cp /home/user/speed3.out "$FOLDER/s-$label-$number.prose" 2> /dev/null
  cp /home/user/speed3.err "$FOLDER/s-$label-$number.prose.err" 2> /dev/null
  answers=bad
  if cmp -s "$COUNT_ANSWER" /home/user/speed2.out && grep -q "^answer ok$" "$FOLDER/s-$label-$number.out"; then
    answers=ok
  fi
  count_ms=$(awk '$1 == "ms" && $3 == "answer" { print $5 }' "$FOLDER/s-$label-$number.out")
  prose_ms=$(awk '$1 == "ms" && $3 == "prose" { print $5 }' "$FOLDER/s-$label-$number.out")
  question_ms=$(awk '$1 == "ms" && $3 == "question" { print $5 }' "$FOLDER/s-$label-$number.out")
  line="$steps run $number: count ${count_ms:-none} prose ${prose_ms:-none} question ${question_ms:-none} load $load exit $status answers $answers"
  echo "$line"
  echo "$line" >> "$FIGURES"
}

steps_lowest() {
  awk -v wanted="$1" '
    wanted != "" && $1 != wanted { next }
    {
      name = $1
      if (!(name in runs)) { order[++kinds] = name }
      runs[name]++
      if ($5 != "none" && (!(name in count) || $5 + 0 < count[name] + 0)) count[name] = $5
      if ($7 != "none" && (!(name in prose) || $7 + 0 < prose[name] + 0)) prose[name] = $7
      if ($15 != "ok") bad[name]++
    }
    END {
      for (k = 1; k <= kinds; k++) {
        name = order[k]
        printf "%s runs %d count %s prose %s badanswers %d\n", name, runs[name], (name in count) ? count[name] : "none", (name in prose) ? prose[name] : "none", bad[name] + 0
      }
    }
  ' "$FIGURES"
}

steps_judge() {
  steps=$1
  base=$2
  if [ -z "$steps" ] || [ -z "$base" ]; then
    fail judge "usage: measure.sh judge <steps> <base steps>"
  fi
  steps_lowest "$steps" > "$FOLDER/judge.tmp"
  steps_lowest "$base" >> "$FOLDER/judge.tmp"
  awk -v steps="$steps" -v base="$base" -v keep="$KEEP_PERCENT" '
    $1 == steps { got = $5; got_prose = $7; got_runs = $3; got_bad = $9 }
    $1 == base { was = $5; was_prose = $7 }
    END {
      if (got == "" || was == "" || got == "none" || was == "none") { print "judge FAILED: no figures for " steps " or " base; exit 1 }
      percent = (was - got) / was * 100
      printf "%s: count %s ms (%d runs, %d bad answers) against %s: %s ms, %.1f%% lower, prose %s against %s\n", steps, got, got_runs, got_bad, base, was, percent, got_prose, was_prose
      if (got_bad > 0) { print "undecided: an answer differed from v16, so the gate decides (measure.sh gate on a build of these steps)"; exit 0 }
      if (percent >= keep) { print "keep" } else { print "back out: under " keep "%" }
    }
  ' "$FOLDER/judge.tmp"
}

steps_profile() {
  steps=$1
  if [ -z "$steps" ]; then
    fail profile "usage: measure.sh profile <steps>"
  fi
  mkdir -p "$FOLDER"
  need_idle profile
  need_cold_cache profile
  label=$(label_of "$steps")
  rm -f "$FOLDER/p-$label.watch"
  LOCAL_LLM_STEPS=$steps bash scripts/watch-cache.sh "$WATCH_LIMIT_MB" "$FOLDER/p-$label" "$BIN/profile" "$COUNT_QUESTION" > /dev/null 2>&1
  status=$?
  if [ "$status" -ne 0 ]; then
    fail profile "exit $status, see $FOLDER/p-$label.err"
  fi
  if ! cmp -s "$COUNT_ANSWER" "$FOLDER/p-$label.out"; then
    fail profile "the answer is not $COUNT_ANSWER"
  fi
  echo "profile ok: $FOLDER/p-$label.err"
}

steps_gate() {
  need_idle gate
  need_cold_cache gate
  mkdir -p "$FOLDER"
  rm -f "$FOLDER/gate-ours.watch"
  bash scripts/watch-cache.sh "$WATCH_LIMIT_MB" "$FOLDER/gate-ours" "$BIN/check_model" ours gpu > /dev/null 2>&1
  status=$?
  if [ "$status" -ne 0 ]; then
    fail gate "check_model ours gpu exit $status, see $FOLDER/gate-ours.err"
  fi
  result=$(cat "$FOLDER/gate-ours.out" "$FOLDER/gate-ours.err" | awk -v least="$MIN_MATCHES" -v most="$MAX_KL" '
    $1 == "top" && $2 == "token" && $3 == "match:" { percent = $4; sub("%", "", percent); matches = int(percent * 93 / 100 + 0.5) }
    $1 == "mean" && $2 == "KL:" { kl = $3 }
    END {
      if (matches == "" || kl == "") { print "no result lines"; exit 1 }
      if (matches < least) { printf "matches %d of 93, the least is %d\n", matches, least; exit 1 }
      if (kl + 0 > most + 0) { printf "mean KL %s, the most is %s\n", kl, most; exit 1 }
      printf "matches %d of 93, mean KL %s", matches, kl
    }')
  if [ "$?" -ne 0 ]; then
    fail gate "$result"
  fi
  echo "gate ok: ours gpu $result"
}

steps_original() {
  need_idle original
  need_cold_cache original
  mkdir -p "$FOLDER"
  rm -f "$FOLDER/gate-original.watch"
  bash scripts/watch-cache.sh "$WATCH_LIMIT_MB" "$FOLDER/gate-original" "$BIN/check_model" original gpu > /dev/null 2>&1
  status=$?
  if [ "$status" -ne 0 ]; then
    fail original "check_model original gpu exit $status, see $FOLDER/gate-original.err"
  fi
  if ! cat "$FOLDER/gate-original.out" "$FOLDER/gate-original.err" | grep -q "scores are within 0.1%"; then
    fail original "no 'scores are within 0.1%' line in $FOLDER/gate-original.*"
  fi
  echo "original ok: within 0.1%"
}

steps_same() {
  drafts=$1
  if [ "$drafts" != 7 ] && [ "$drafts" != 0 ]; then
    fail same "usage: measure.sh same 7 | same 0 (drop the cache between them), then measure.sh compare"
  fi
  need_idle same
  need_cold_cache same
  mkdir -p "$FOLDER"
  rm -f "$FOLDER/same-$drafts.watch"
  bash scripts/watch-cache.sh "$WATCH_LIMIT_MB" "$FOLDER/same-$drafts" "$BIN/generate" --draft "$drafts" "$PROSE_QUESTION" > /dev/null 2>&1
  status=$?
  if [ "$status" -ne 0 ]; then
    fail same "generate --draft $drafts exit $status, see $FOLDER/same-$drafts.err"
  fi
  echo "same $drafts ok: $(wc -c < "$FOLDER/same-$drafts.out") bytes of text in $FOLDER/same-$drafts.out"
}

steps_compare() {
  if [ ! -s "$FOLDER/same-7.out" ]; then
    fail same "$FOLDER/same-7.out is empty or missing"
  fi
  if ! cmp -s "$FOLDER/same-7.out" "$FOLDER/same-0.out"; then
    fail same "--draft 0 and --draft 7 gave different text, see $FOLDER/same-0.out and same-7.out"
  fi
  echo "compare ok: --draft 0 and --draft 7 gave the same $(wc -c < "$FOLDER/same-7.out") bytes of text"
}

case "$mode" in
  tests) steps_tests ;;
  run) steps_run "$2" ;;
  lowest) steps_lowest "$2" ;;
  judge) steps_judge "$2" "$3" ;;
  profile) steps_profile "$2" ;;
  gate) steps_gate ;;
  original) steps_original ;;
  same) steps_same "$2" ;;
  compare) steps_compare ;;
  *) echo "usage: measure.sh tests | run <steps> | lowest [steps] | judge <steps> <base> | profile <steps> | gate | original | same <7|0> | compare" ;;
esac
