#!/bin/bash
limit_mb=$1
log=$2
shift 2
"$@" > "$log.out" 2> "$log.err" &
pid=$!
while kill -0 "$pid" 2> /dev/null; do
  cache_mb=$(free -m | awk '/^Mem:/ {print $6}')
  echo "$(date +%T) buff/cache $cache_mb MB" >> "$log.watch"
  if [ "$cache_mb" -gt "$limit_mb" ]; then
    kill "$pid"
    wait "$pid"
    echo "$(date +%T) STOPPED: buff/cache over $limit_mb MB" | tee -a "$log.watch"
    exit 2
  fi
  sleep 10
done
wait "$pid"
status=$?
cat "$log.out"
cat "$log.err" >&2
exit $status
