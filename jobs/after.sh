#!/bin/bash
# after.sh <worker_log_to_wait_for> <plan> <gpu> : start a worker once the previous worker on that GPU is done
until grep -q "worker done" $1 2>/dev/null; do sleep 10; done
cd /path/to/horizonserve/v2
exec srun --jobid=6813446 --overlap -N1 bash code/jobs/run_worker.sh $2 $3
