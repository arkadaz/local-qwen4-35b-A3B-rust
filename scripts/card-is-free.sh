#!/bin/bash
MOST_USED_MIB=2500

for name in serve generate profile check_model record_expert_u; do
  if pgrep -x "$name" > /dev/null; then
    echo "$name is running"
    exit 1
  fi
done

used_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
case "$used_mib" in
  ''|*[!0-9]*)
    echo "nvidia-smi gives no memory figure: $used_mib"
    exit 1
    ;;
esac
if [ "$used_mib" -gt "$MOST_USED_MIB" ]; then
  echo "another program holds the card: $used_mib MiB of VRAM in use, the limit is $MOST_USED_MIB"
  exit 1
fi
