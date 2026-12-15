#!/bin/bash
# pwtest.sh <model> <gpu> <closed_per_class> <outdir> : isolated requests for every paper-like class
source $(dirname $0)/env.sh
cd $CODE; export PYTHONPATH=$CODE
M=$1; G=$2; N=$3; O=$4; mkdir -p $O
$PY -c "
from pathlib import Path
from horizon.client import make_trace, write_trace
tr = make_trace('$M', 2.0, 0.5, 400, 99, Path('$V/data/pools'), workload='paper')
write_trace(tr, Path('$O/trace.jsonl'))"
$PY -m horizon.client --url http://127.0.0.1:$((18590+G)) --model $M --trace $O/trace.jsonl --pools $V/data/pools \
  --out $O/requests.jsonl --slo '{"text":1000,"audio":1000,"image":1000}' --timeout '{"text":300,"audio":300,"image":300}' --closed $N
