#!/bin/bash
#SBATCH -p batch
#SBATCH -N1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 04:00:00
#SBATCH -J horizonserve.main
#SBATCH -o /path/to/horizonserve/v2/logs/main_%j.out
# 8-GPU HorizonServe campaign: one worker per GPU, priority-ordered queues, hard deadline.
source /path/to/horizonserve/v2/code/jobs/env.sh
PLAN=${PLAN:-$V/code/plans/main.json}
cd $CODE
export PYTHONPATH=$CODE
START=$(date +%s)
DEADLINE=$((START + 3*3600 + 40*60))   # leave ~20 min for analysis + slack
echo "## node $(hostname) job $SLURM_JOB_ID start $(date -Is) deadline $(date -d @$DEADLINE -Is)"
nvidia-smi --query-gpu=index,name,driver_version,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,name --format=csv
until [ -f $PLAN ]; do echo "waiting for $PLAN"; sleep 30; done
RES=$($PY -c "import json;print(json.load(open('$PLAN'))['results'])")
mkdir -p $RES/logs; cp $PLAN $RES/logs/plan_$SLURM_JOB_ID.json
$PY -m horizon.orchestrate traces --plan $PLAN
for g in $($PY -c "import json;print(' '.join(json.load(open('$PLAN'))['gpus']))"); do
  $PY -u -m horizon.orchestrate worker --plan $PLAN --gpu $g --deadline $DEADLINE > $RES/logs/worker_gpu${g}_$SLURM_JOB_ID.out 2>&1 &
  sleep 15
done
wait
echo "## workers done $(date -Is)"
PYTHONPATH=$CODE:$V/pylib $PY -m horizon.analyze $RES --plans $PLAN > $RES/logs/analyze_$SLURM_JOB_ID.out 2>&1
echo "## analyze exit $? $(date -Is)"
