#!/bin/bash
# shm_sweeper.sh <seconds>: delete BAGEL text-path Thinker KV files (never consumed by the DiT) >3 s old
END=$(( $(date +%s) + $1 )); N=0
while [ $(date +%s) -lt $END ]; do
  c=$(find /dev/shm -maxdepth 1 -name '*omni_0_to_1_kv_cache_chatcmpl-hzt*' ! -newermt '-3 seconds' -print -delete | wc -l)
  N=$((N + c)); [ $((SECONDS % 60)) -eq 0 ] && echo "$(date +%H:%M:%S) swept_total=$N $(df -h /dev/shm | tail -1)"
  sleep 1
done
