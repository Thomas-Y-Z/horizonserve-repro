#!/bin/bash
# preflight step 1: build green lib, data pools
source $(dirname $0)/env.sh
mkdir -p $V/build $V/data/pools
H=$RT/venv/lib/python3.12/site-packages/nvidia/cuda_runtime/include
cc -Wall -O2 -fPIC -shared -I"$H" $CODE/horizon/green_ladder.c -L$COMPAT -l:libcuda.so.1 -o $V/build/green_ladder.so && echo BUILD_OK
cd $CODE && $PY -m horizon.prepare_data $V && echo DATA_OK
ls -la $V/data/pools
