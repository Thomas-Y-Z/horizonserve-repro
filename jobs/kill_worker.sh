#!/bin/bash
# kill_worker.sh <gpu> : stop orchestrate workers for this GPU and the server on its port (PID-resolved)
G=$1; PORT=$((18590+G))
for p in $(ps -u $USER -o pid=,cmd= | awk -v g="--gpu $G" 'index($0, g) && /horizon.orchestrate worker/ {print $1}'); do kill -TERM $p; done
bash $(dirname $0)/kill_server.sh $PORT
rm -f /dev/shm/horizon_ctrl_gpu${G}_*
