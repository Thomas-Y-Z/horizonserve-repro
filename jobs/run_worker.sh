#!/bin/bash
# run_worker.sh <plan.json> <gpu> [deadline_epoch]
source $(dirname $0)/env.sh
cd $CODE
export PYTHONPATH=$CODE
exec $PY -u -m horizon.orchestrate worker --plan $1 --gpu $2 --deadline ${3:-inf}
