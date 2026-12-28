#!/bin/bash
# Both tool-call fixes of v0.40.26 on the CUDA image, with the release before it as the control: one test container per
# build on GPU0, never production's port. toolcalls-0426.py says what is asked.
set -u
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
for v in GATE_RUNS GATE_STORE_VOLUME GATE_GPU GATE_CPUS; do [ -n "${!v:-}" ] || { echo "### $GATE_HOST_ENV sets no $v"; exit 2; }; done
S=${S:?S=the fold task directory}; HERE=$(cd "$(dirname "$0")" && pwd); C=toolcalls-0426; PORT=11588
GPU_FIT=${GPU_FIT:-$GATE_RUNS/tools/gpu-fit.sh}; . "$GPU_FIT" || { echo "### no GPU-fit helper at $GPU_FIT"; exit 2; }; mkdir -p "$S/jitcache"
IMAGES=${IMAGES:-"maxusai/ollama:v0.40.25-dynres maxusai/ollama:sync-0.40.26-fold"}
MODELS=${MODELS:-"qwen3.5:9b-q4_K_M qwen4:35b-a3b-q4_K_M gemma4:e4b-it-q4_K_M nemotron3:33b-q4_K_M qwen3-vl:4b-thinking-q4_K_M muse-glimmer:30b-q4_K_M-dflash"}
trap 'docker rm -f $C >/dev/null 2>&1' EXIT; trap 'exit 130' INT TERM
for img in $IMAGES; do
  wait_fit "${NEED:-60000}" "tool calls on $img"
  docker run -d --name $C --gpus "\"device=$GATE_GPU\"" --cpuset-cpus "$GATE_CPUS" -v "$GATE_STORE_VOLUME":/root/.ollama -v "$S/jitcache:/jitcache" \
    -e CUDA_CACHE_PATH=/jitcache/nv -e OLLAMA_KV_CACHE_TYPE=f16 -e OLLAMA_FORMAT_TWO_PASS=1 -e OLLAMA_KV_CACHE_DISK_SIZE=0 -e OLLAMA_NOPRUNE=true \
    -e OLLAMA_MAX_LOADED_MODELS=1 -e OLLAMA_NUM_PARALLEL=1 -e OLLAMA_HOST=0.0.0.0:11434 -p 127.0.0.1:$PORT:11434 "$img" >/dev/null || exit 1
  for i in $(seq 90); do curl -sf --max-time 3 http://127.0.0.1:$PORT/api/version >/dev/null && break; sleep 1; done
  python3 "$HERE/toolcalls-0426.py" http://127.0.0.1:$PORT $MODELS; echo "### rc $?, panics $(docker logs $C 2>&1 | grep -ciE 'panic|SIGSEGV'), OOM $(docker logs $C 2>&1 | grep -c 'out of memory')"
  docker rm -f $C >/dev/null
done
echo "### TOOLCALLS-0426 DONE $(date '+%F %T')"
