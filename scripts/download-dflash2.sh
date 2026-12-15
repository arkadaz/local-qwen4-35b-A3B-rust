#!/usr/bin/env bash
set -euo pipefail

revision=c5a9152602aa9af9165e518f1df3aa09688217fe
base=https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/resolve/$revision
dir=/home/user/models/qwen4-dflash2

stop() {
    echo "$1" >&2
    exit 1
}

local_size() {
    if [ -f "$dir/$1" ]; then
        stat -c %s "$dir/$1"
    else
        echo 0
    fi
}

fetch() {
    local name=$1
    local want=$2
    local have
    have=$(local_size "$name")
    if [ "$have" -eq "$want" ]; then
        echo "have $name"
        return
    fi
    echo "get $name: $have of $want bytes"
    curl -fL --progress-bar --proto '=https' --proto-redir '=https' -C - -o "$dir/$name" "$base/$name" || stop "download failed: $name"
    [ "$(local_size "$name")" -eq "$want" ] || stop "wrong size after the download: $name"
}

mkdir -p "$dir"
fetch model.safetensors 790326328
fetch config.json 2072
