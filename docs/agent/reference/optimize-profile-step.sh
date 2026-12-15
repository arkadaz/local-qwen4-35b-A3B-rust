#!/bin/bash
folder=${FOLDER:-/home/user/v24-t1}
question="Count from 1 to 50, separated by commas."

rows_sum() {
  awk -v wanted="$2" '
    BEGIN { count = split(wanted, names, "|") }
    /^answering:/ { on = 1 }
    on && NF >= 4 {
      label = $1
      for (i = 2; i <= NF - 3; i++) label = label " " $i
      for (n = 1; n <= count; n++) if (label == names[n]) sum += $(NF - 1)
    }
    END { printf "%.2f", sum }
  ' "$1"
}

figures() {
  echo "T $(rows_sum "$1" "total") W $(rows_sum "$1" "host: stage|host: selector") stage $(rows_sum "$1" "host: stage") selector $(rows_sum "$1" "host: selector")"
}

run() {
  state=$1
  profile="$folder/bin-$state/profile"
  cd /mnt/d/Local-LLM || exit 1
  if [ ! -x "$profile" ]; then
    echo "no binary $profile"
    exit 1
  fi
  for name in serve generate profile check_model; do
    if pgrep -x "$name" > /dev/null; then
      echo "$name is running"
      exit 1
    fi
  done
  cache_mb=$(free -m | awk '/^Mem:/ {print $6}')
  if [ "$cache_mb" -ge 5000 ]; then
    echo "buff/cache is $cache_mb MB, drop it first"
    exit 1
  fi
  number=1
  while [ -e "$folder/p-$state-$number.err" ]; do
    number=$((number + 1))
  done
  log="$folder/p-$state-$number"
  load=$(cut -d' ' -f1 /proc/loadavg)
  rm -f "$log.watch"
  bash scripts/watch-cache.sh 45000 "$log" "$profile" "$question" > /dev/null 2>&1
  status=$?
  answer=bad
  if cmp -s /home/user/v16-count-before.txt "$log.out"; then
    answer=ok
  fi
  line="$state run $number: $(figures "$log.err") load $load exit $status answer $answer"
  echo "$line"
  echo "$line" >> "$folder/figures.txt"
}

lowest() {
  for file in "$folder"/p-"$1"-*.err; do
    figures "$file"
  done | awk '
    { runs++; for (i = 2; i <= 8; i += 2) if (runs == 1 || $i < least[i]) least[i] = $i }
    END { print "runs " runs " T " least[2] " W " least[4] " stage " least[6] " selector " least[8] }'
}

case "$1" in
  run) run "$2" ;;
  lowest) lowest "$2" ;;
  figures) figures "$2" ;;
  *) echo "usage: profile-step.sh run <state> | lowest <state> | figures <profile.err>" ;;
esac
