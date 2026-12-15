#!/usr/bin/env bash
set -euo pipefail

results=/mnt/d/Local-LLM/bench/results.csv
size_bytes=$((4 * 1024 * 1024 * 1024))
run=$(date +%s)

measure() {
    name=$1
    file=$2/disk-test.bin
    head -c "$size_bytes" /dev/urandom > "$file"
    sync
    echo 3 > /proc/sys/vm/drop_caches
    start=$(date +%s%N)
    dd if="$file" of=/dev/null bs=16M status=none
    end=$(date +%s%N)
    rm "$file"
    ms=$(( (end - start) / 1000000 ))
    gb_per_s=$(awk "BEGIN { printf \"%.2f\", $size_bytes / ($ms * 1000000) }")
    echo "disk read $name: $gb_per_s GB/s"
    echo "$run,disk read $name,$ms,$gb_per_s,0.0" >> "$results"
}

measure linux /home/user
measure mnt_d /mnt/d/Local-LLM/bench
