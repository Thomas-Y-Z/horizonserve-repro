#!/bin/bash
source $(dirname $0)/env.sh
cd $CODE
export PYTHONPATH=$CODE:$V/pylib LD_LIBRARY_PATH=$COMPAT:$LD_LIBRARY_PATH
exec $PY -u -m horizon.microbench "$@"
