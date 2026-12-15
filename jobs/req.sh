#!/bin/bash
# quick single request: req.sh <port> <model> <modality>
P=$1; M=$2; MOD=$3
if [ "$MOD" = image ]; then
curl -s -m 300 http://127.0.0.1:$P/v1/chat/completions -H 'Content-Type: application/json' -d "{\"model\":\"$M\",\"request_id\":\"hzi0001000001w25\",\"messages\":[{\"role\":\"user\",\"content\":\"A photo of sushi on a wooden plate\"}],\"modalities\":[\"image\"],\"max_tokens\":1}" | head -c 400
else
curl -s -m 300 http://127.0.0.1:$P/v1/chat/completions -H 'Content-Type: application/json' -d "{\"model\":\"$M\",\"request_id\":\"hz${MOD:0:1}0001000002\",\"messages\":[{\"role\":\"user\",\"content\":\"Explain why the sky is blue in two sentences.\"}],\"modalities\":[\"$MOD\"],\"max_tokens\":64}" | head -c 400
fi
echo
