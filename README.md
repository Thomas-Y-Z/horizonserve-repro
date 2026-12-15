# Reproducing HorizonServe on H100

This repository holds the code, experiment plans and results for my reproduction of
*HorizonServe* (arXiv:2608.01785) on vLLM-Omni 0.16 with Qwen2.5-Omni-7B and BAGEL-7B-MoT on 8× H100 80GB.

## Layout

| path | contents |
|---|---|
| `horizon/` | the implementation: scheduler (urgency ordering, long-path admission cap, path rotation), Green Context SM ladder (`green.py`, `green_ladder.c`), bandwidth-feedback spatial controller (`worker.py`), load generator (`client.py`), experiment orchestrator, analysis and report builders |
| `horizon_site/` | `sitecustomize` hooks loaded into the vLLM-Omni server processes |
| `jobs/` | Slurm and shell launchers (`main.sh`, `pwjob.sh`, `run_worker.sh`, ...) |
| `plans/` | experiment plans (JSON): which policy / rate / seed runs on which GPU |
| `results/h100/` | text-only shared-stage workload: per-run summary (`summary_all.csv`), paired per-request effects, figures, microbenchmarks, calibration, traces |
| `results/paper_workload/` | paper-style multimodal workload: calibration (isolated latencies, SLOs), traces, `pwreport.md` with full per-class tables |

Raw per-request logs and server logs (~2 GB) are not included.

## Running

Paths are configured through `jobs/env.sh`; set `HZ_ROOT` to a directory holding the vLLM-Omni
runtime (`run/.runtime/venv`), model weights and `v2/` (this repository checked out as `v2/code`).
Placeholder paths `/path/to/horizonserve` in plans and calibration files mark where your own root goes.

```bash
# build the Green Context helper
cc -O2 -fPIC -shared -I$CUDA_HOME/include horizon/green_ladder.c -lcuda -o $V/build/green_ladder.so
# pre-generate traces, then run one worker per GPU
python -m horizon.orchestrate traces --plan plans/main.json
sbatch jobs/main.sh                       # or: bash jobs/run_worker.sh plans/main.json <gpu>
# analysis
python -m horizon.analyze <results_dir> --plans plans/main.json
python -m horizon.pwreport <results_pw_dir>
```

On the driver I used, Green Context partitions only throttle another process when MPS is active,
so the HorizonServe runs use MPS underneath.
