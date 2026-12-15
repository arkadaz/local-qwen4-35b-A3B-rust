#!/bin/bash
BRANCH=vibe/v27
TREES=/home/user/wt
TARGETS=/home/user/target
SEED=/home/user/target/local-llm
GPU_LOCK=/home/user/gpu.lock
TASKS="t2 t3 t4 t5 t6"
cd "$(dirname "$0")/../../.." || exit 1

usage() {
  echo "usage: bash docs/agent/v27/wt.sh open <task> | static <task> | test <task> <filter> | build <task> | ptxas <task> <kernel> | run <task> <command...> | gpu <task> <command...> | merge <task> | status | drop <task>"
  echo "tasks: $TASKS (run it in WSL, from the project folder, on $BRANCH)"
  exit 2
}

fail() {
  echo "wt FAILED: $1"
  exit 1
}

known_task() {
  for name in $TASKS; do
    if [ "$name" = "$1" ]; then
      return 0
    fi
  done
  fail "unknown task $1, the tasks are $TASKS"
}

tree_of() {
  echo "$TREES/v27-$1"
}

branch_of() {
  echo "vibe/v27-$1"
}

target_of() {
  echo "$TARGETS/v27-$1"
}

tag_of() {
  printf '%s' "$1" | tr 't' 'T'
}

is_merged() {
  git log --format=%s "$BRANCH" | grep -qF "(v27 $(tag_of "$1"))"
}

on_version_branch() {
  if [ "$(git branch --show-current)" != "$BRANCH" ]; then
    fail "the project folder is on $(git branch --show-current), not on $BRANCH"
  fi
}

wt_open() {
  task=$1
  known_task "$task"
  on_version_branch
  if ! git log --format=%s "$BRANCH" | grep -qF "(v27 T1)"; then
    fail "T1 is not on $BRANCH yet: every parallel task starts from its commit"
  fi
  if [ -e "$(tree_of "$task")" ]; then
    fail "$(tree_of "$task") exists already"
  fi
  if [ -z "$(git config user.name)" ] || [ -z "$(git config user.email)" ]; then
    fail "git has no user.name or user.email in WSL: git config user.name <name> and git config user.email <email> in this repository"
  fi
  mkdir -p "$TREES" "$TARGETS"
  git worktree add -b "$(branch_of "$task")" "$(tree_of "$task")" "$BRANCH" > /dev/null || fail "git worktree add"
  if [ ! -d "$(target_of "$task")" ]; then
    cp -a "$SEED" "$(target_of "$task")" || fail "copy $SEED to $(target_of "$task")"
  fi
  echo "opened $(tree_of "$task") on $(branch_of "$task"), cargo target $(target_of "$task")"
}

wt_run() {
  task=$1
  known_task "$task"
  shift
  if [ "$#" -eq 0 ]; then
    fail "no command to run"
  fi
  cd "$(tree_of "$task")" 2> /dev/null || fail "no tree for $task: bash docs/agent/v27/wt.sh open $task"
  CARGO_TARGET_DIR="$(target_of "$task")" "$@"
}

wt_gpu() {
  task=$1
  known_task "$task"
  shift
  echo "$(date +%T) waiting for $GPU_LOCK, load $(cut -d' ' -f1 /proc/loadavg)"
  flock "$GPU_LOCK" bash "$0" run "$task" "$@"
}

wt_static() {
  task=$1
  known_task "$task"
  wt_run "$task" bash -c "cargo fmt --check && cargo clippy --all-targets -- -D warnings"
}

wt_test() {
  task=$1
  known_task "$task"
  filter=$2
  if [ -z "$filter" ]; then
    fail "usage: test <task> <test path or prefix>, for example gpu::dense::tests"
  fi
  out="$TREES/v27-$task.test.out"
  wt_gpu "$task" bash -c "cargo clean -p local-llm && cargo oxide test --arch sm_120a -- $filter" > "$out" 2>&1
  status=$?
  grep -E "^test |^test result" "$out"
  echo "exit $status, the whole output is in $out"
  return "$status"
}

wt_build() {
  task=$1
  known_task "$task"
  wt_run "$task" bash -c "cargo clean -p local-llm && cargo oxide build --arch sm_120a"
}

wt_ptxas() {
  task=$1
  known_task "$task"
  kernel=$2
  if [ -z "$kernel" ]; then
    fail "usage: ptxas <task> <kernel name>"
  fi
  cd "$(tree_of "$task")" 2> /dev/null || fail "no tree for $task"
  /usr/local/cuda/bin/ptxas -v -arch=sm_120a -o /dev/null local_llm.ptx 2>&1 | grep -A3 "Compiling entry function .*$kernel"
}

wt_merge() {
  task=$1
  known_task "$task"
  on_version_branch
  if ! git diff --quiet || ! git diff --cached --quiet; then
    fail "the project folder has changes that are not committed (a cherry-pick waiting? finish it first)"
  fi
  if is_merged "$task"; then
    fail "$(tag_of "$task") is on $BRANCH already"
  fi
  if ! git rev-parse --verify -q "$(branch_of "$task")" > /dev/null; then
    fail "no branch $(branch_of "$task")"
  fi
  count=$(git rev-list --count "$BRANCH..$(branch_of "$task")")
  if [ "$count" -eq 0 ]; then
    fail "$(branch_of "$task") holds no commit beyond $BRANCH"
  fi
  git cherry-pick "$BRANCH..$(branch_of "$task")" || fail "conflict: fix the files, git add them, git cherry-pick --continue, then merge the next task"
  echo "merged $count commits of $(branch_of "$task")"
}

wt_status() {
  git worktree list
  for task in $TASKS; do
    if git rev-parse --verify -q "$(branch_of "$task")" > /dev/null; then
      if is_merged "$task"; then
        state=merged
      else
        state="not merged"
      fi
      loose=$(git -C "$(tree_of "$task")" status --short 2> /dev/null | wc -l)
      echo "$task: $(git rev-list --count "$BRANCH..$(branch_of "$task")") commits beyond $BRANCH, $state, $loose files not committed"
    else
      echo "$task: not opened"
    fi
  done
}

wt_drop() {
  task=$1
  known_task "$task"
  if [ "$FORCE" != 1 ] && ! is_merged "$task"; then
    fail "$(tag_of "$task") is not on $BRANCH: merge it first, or FORCE=1 to throw the work away"
  fi
  git worktree remove --force "$(tree_of "$task")" 2> /dev/null
  git branch -D "$(branch_of "$task")" 2> /dev/null
  rm -rf "$(target_of "$task")"
  echo "dropped $task"
}

mode=$1
shift
case "$mode" in
  open) wt_open "$@" ;;
  static) wt_static "$@" ;;
  test) wt_test "$@" ;;
  build) wt_build "$@" ;;
  ptxas) wt_ptxas "$@" ;;
  run) wt_run "$@" ;;
  gpu) wt_gpu "$@" ;;
  merge) wt_merge "$@" ;;
  status) wt_status ;;
  drop) wt_drop "$@" ;;
  *) usage ;;
esac
