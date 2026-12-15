# common environment for HorizonServe v2 on the compute nodes
export R=${HZ_ROOT:?set HZ_ROOT to the directory holding v2/, run/, compat/}
export V=$R/v2
export CODE=$V/code
export RT=$R/run/.runtime
export PY=$RT/venv/bin/python
export COMPAT=$R/compat/12-8/usr/local/cuda-12.8/compat
export QWEN_MODEL=$RT/model
export BAGEL_MODEL=$V/models/BAGEL-7B-MoT
export HF_HOME=$V/hfcache HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID
export HORIZON_CODE=$CODE
export HORIZON_GREEN_LIBRARY=$V/build/green_ladder.so
export PATH=$RT/venv/bin:$PATH
