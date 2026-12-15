#!/bin/bash
folder=${FOLDER:-/home/user/v24-t1}
root=${ROOT:-/mnt/d/Local-LLM}
binary=${BINARY:-/home/user/target/local-llm/release/profile}
files="src/weights.rs src/cpu/ngram.rs src/cpu/model.rs src/gpu/model.rs"
cd "$root" || exit 1

copy_name() {
  echo "$1" | tr '/' '-'
}

case "$1" in
  save)
    mkdir -p "$folder/$2" || exit 1
    for file in $files; do
      cp "$file" "$folder/$2/$(copy_name "$file")" || exit 1
    done
    echo "saved $2"
    ;;
  restore)
    for file in $files; do
      cp "$folder/$2/$(copy_name "$file")" "$file" || exit 1
      cmp "$file" "$folder/$2/$(copy_name "$file")" || exit 1
    done
    echo "restored $2"
    ;;
  same)
    for file in $files; do
      cmp "$file" "$folder/$2/$(copy_name "$file")" || exit 1
    done
    echo "same as $2"
    ;;
  bin)
    mkdir -p "$folder/bin-$2" || exit 1
    cp "$binary" "$folder/bin-$2/profile" || exit 1
    ls -l --time-style=full-iso "$folder/bin-$2/profile"
    ;;
  patch)
    for file in $files; do
      diff -u --label "a/$file" --label "b/$file" "$folder/$2/$(copy_name "$file")" "$folder/$3/$(copy_name "$file")"
    done > "$folder/$2-to-$3.patch"
    echo "wrote $folder/$2-to-$3.patch"
    ;;
  apply)
    patch -p1 --dry-run < "$2" || exit 1
    patch -p1 < "$2" || exit 1
    echo "applied $2"
    ;;
  *)
    echo "usage: state.sh save <label> | restore <label> | same <label> | bin <label> | patch <from> <to> | apply <patch file>"
    ;;
esac
