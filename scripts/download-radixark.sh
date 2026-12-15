#!/usr/bin/env bash
set -euo pipefail

revision=b5e5f103d0413640b83981af5b9cb932fd0e6d53
base=https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/resolve/$revision
dir=/home/user/models/radixark
name=model-00006-of-00011.safetensors
want=5001858732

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

mkdir -p "$dir"
have=$(local_size "$name")
if [ "$have" -eq "$want" ]; then
    echo "have $name"
else
    echo "get $name: $have of $want bytes"
    curl -fL --progress-bar --proto '=https' --proto-redir '=https' -C - -o "$dir/$name" "$base/$name" || stop "download failed: $name"
    [ "$(local_size "$name")" -eq "$want" ] || stop "wrong size after the download: $name"
fi
