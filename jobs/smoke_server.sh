#!/bin/bash
# usage: smoke_server.sh <model> <gpu> <outdir> [flags]
source $(dirname $0)/env.sh
cd $CODE
export PYTHONPATH=$CODE
exec $PY -u -m horizon.server "$@" --hold
