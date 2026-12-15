#!/usr/bin/env bash
set -euo pipefail

revision=c93e56b88723044caa5fb44d752795e41f7a0cc8
base=https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/$revision
dir=/home/user/models/qwen4-original
weight_count=33
small_files=(
    .gitattributes
    LICENSE
    README-tokenizer.md
    README.md
    config.json
    configuration.json
    encoding_qwen4.py
    generation_config.json
    model.safetensors.index.json
    preprocessor_config.json
    processing_qwen4.py
    processor_config.json
    qwen4_detector.py
    tiktoken.model
    tokenization_qwen4.py
    tokenizer-compat/chat_template.jinja
    tokenizer-compat/merges.txt
    tokenizer-compat/tokenizer.json
    tokenizer-compat/tokenizer_config.json
    tokenizer-compat/vocab.json
    tokenizer_config.json
    video_preprocessor_config.json
)

stop() {
    echo "$1" >&2
    exit 1
}

weight_name() {
    printf 'model-%05d-of-%05d.safetensors' "$1" "$weight_count"
}

remote_size() {
    curl -fsSIL --proto '=https' --proto-redir '=https' "$base/$1" | tr -d '\r' | awk 'tolower($1) == "content-length:" { size = $2 } END { print size }'
}

local_size() {
    if [ -f "$dir/$1" ]; then
        stat -c %s "$dir/$1"
    else
        echo 0
    fi
}

get_file() {
    local name=$1
    local want
    local have
    mkdir -p "$(dirname "$dir/$name")"
    want=$(remote_size "$name") || stop "cannot read the size of $name"
    [ -n "$want" ] || stop "cannot read the size of $name"
    have=$(local_size "$name")
    if [ "$have" -eq "$want" ]; then
        echo "have $name"
        return
    fi
    echo "get $name: $have of $want bytes"
    curl -fL --progress-bar --proto '=https' --proto-redir '=https' -C - -o "$dir/$name" "$base/$name" || stop "download failed: $name"
    [ "$(local_size "$name")" -eq "$want" ] || stop "wrong size after the download: $name"
}

get_header() {
    local name=$1
    local out=$dir/headers/$name
    local have
    local header_length
    mkdir -p "$dir/headers"
    have=$(local_size "headers/$name")
    if [ "$have" -gt 0 ]; then
        header_length=$(od -An -t u8 -N 8 "$out" | tr -d ' ')
        if [ "$have" -eq $((8 + header_length)) ]; then
            echo "have headers/$name"
            return
        fi
    fi
    header_length=$(curl -fsSL --proto '=https' --proto-redir '=https' --range 0-7 "$base/$name" | od -An -t u8 | tr -d ' ') || stop "download failed: headers/$name"
    curl -fsSL --proto '=https' --proto-redir '=https' --range "0-$((8 + header_length - 1))" -o "$out" "$base/$name" || stop "download failed: headers/$name"
    [ "$(stat -c %s "$out")" -eq $((8 + header_length)) ] || stop "wrong size after the download: headers/$name"
    echo "get headers/$name: $have of $((8 + header_length)) bytes"
}

for name in "${small_files[@]}"; do
    get_file "$name"
done
echo "small files done"

for ((i = 1; i <= weight_count; i++)); do
    get_header "$(weight_name "$i")"
done
echo "headers done"

for ((i = 1; i <= weight_count; i++)); do
    get_file "$(weight_name "$i")"
done
echo "weight files done"
