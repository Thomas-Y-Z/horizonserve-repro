#!/bin/bash
# kill the smoke server process group for a given port (resolve PIDs first; never pkill -f)
PORT=$1
for p in $(ps -u $USER -o pid=,cmd= | awk -v port="--port $PORT" 'index($0, port) && /vllm-omni serve/ {print $1}'); do
  pg=$(ps -o pgid= -p $p | tr -d ' '); [ -n "$pg" ] && kill -TERM -- -$pg 2>/dev/null
done
sleep 8
for p in $(ps -u $USER -o pid=,cmd= | awk -v port="--port $PORT" 'index($0, port) && /vllm-omni serve/ {print $1}'); do
  pg=$(ps -o pgid= -p $p | tr -d ' '); [ -n "$pg" ] && kill -KILL -- -$pg 2>/dev/null
done
echo killed $PORT
