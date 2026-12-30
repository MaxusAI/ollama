#!/bin/bash
# OCRBench rows 0-999, all JPEG, on production's build and on the v0.40.26 fold, on GPU0. The vision gates
# send PNGs only, so this is the one that sees a change in how a JPEG is decoded or an image is handed to the model.
# Test ports only. Where both arms fit they share the GPU, so the seconds are not a speed result. Ends with the paired table.
# usage: S=<fold task dir> WANTF=<fold stamp> EXTIMGS=<a suite's extimgs, rows and images cached> jpeg-0426.sh
set -u
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
for v in GATE_RUNS GATE_STORE_VOLUME GATE_GPU GATE_CPUS; do [ -n "${!v:-}" ] || { echo "### $GATE_HOST_ENV sets no $v"; exit 2; }; done
S=${S:?S=the fold task directory, holding the worktree at S/wt}; WANTF=${WANTF:?WANTF=the fold image stamp}; EXTIMGS=${EXTIMGS:?EXTIMGS=cached rows and images}
IMGF=${IMGF:-maxusai/ollama:sync-0.40.26-fold}; IMGP=maxusai/ollama:v0.40.25-dynres; WANTP=0.40.25-dynres-0-geaed741
MODELS=${MODELS:-"gemma4:31b-it-q4_K_M qwen3.8:27b-q4_K_M qwen3.6:35b-a3b-q4_K_M qwen4:35b-a3b-q4_K_M gemma4:31b-nvfp4"}; LIMIT=${LIMIT:-1000}
MLX_LIMIT=${MLX_LIMIT:-39728447488}  # 37 GiB: gemma4:31b-nvfp4 is refused below 34.6 GiB and peaks at 35.7 GiB on these rows
GPU_FIT=${GPU_FIT:-$GATE_RUNS/tools/gpu-fit.sh}; . "$GPU_FIT" || { echo "### no GPU-fit helper at $GPU_FIT"; exit 2; }
V=$GATE_RUNS/jpeg-0426; mkdir -p "$V/log" "$S/jitcache"
[ -e "$V/extbench.py" ] || { cp -r "$S"/wt/docs/maxusai/vision-suite/. "$V/" && ln -s "$EXTIMGS" "$V/extimgs"; }
[ -e "$V/extimgs/ocrbench" ] || { echo "### no cached OCRBench under $EXTIMGS"; exit 2; }
ts() { date '+%F %T'; }
down() { local c; for c in jpeg0426-prod jpeg0426-fold; do docker inspect $c >/dev/null 2>&1 && { docker logs $c >> "$V/log/$c.log" 2>&1; docker rm -f $c >/dev/null 2>&1; }; done; }
trap 'down; echo "### teardown $(ts), GPU$GATE_GPU $(gpu_free) MiB free"' EXIT; trap 'kill $(jobs -p) 2>/dev/null; exit 130' INT TERM
up() { # <name> <image> <stamp> <port>
  local i v=""
  docker run -d --name $1 --gpus "\"device=$GATE_GPU\"" --cpuset-cpus "$GATE_CPUS" -v "$GATE_STORE_VOLUME":/root/.ollama -v "$S/jitcache:/jitcache" -e CUDA_CACHE_PATH=/jitcache/nv \
    -e MLX_PTX_CACHE_DIR=/jitcache/mlx-ptx-sm120-30cf178b -e OLLAMA_MLX_MEMORY_LIMIT=$MLX_LIMIT -e OLLAMA_MLX_DRAFT_UNDER_GRAMMAR=0 -e OLLAMA_KV_CACHE_TYPE=f16 \
    -e OLLAMA_FORMAT_TWO_PASS=1 -e OLLAMA_KV_CACHE_DISK_SIZE=0 -e OLLAMA_NOPRUNE=true -e OLLAMA_MAX_LOADED_MODELS=1 -e OLLAMA_NUM_PARALLEL=1 \
    -e OLLAMA_HOST=0.0.0.0:11434 -p 127.0.0.1:$4:11434 "$2" >/dev/null || return 1
  for i in $(seq 90); do v=$(curl -sf --max-time 3 http://127.0.0.1:$4/api/version | sed -n 's/.*"version":"\([^"]*\)".*/\1/p'); [ -n "$v" ] && break; sleep 1; done
  [ "$v" = "$3" ] || { echo "### $1 serves '${v:-nothing}', not $3"; return 1; }; }
answers() { # <port> <model>: one short request, so a model that cannot load stops the run instead of failing 1,000 times
  local o; o=$(curl -s --max-time 1500 http://127.0.0.1:$1/api/generate -d "{\"model\":\"$2\",\"prompt\":\"Say yes.\",\"think\":false,\"stream\":false,\"options\":{\"num_ctx\":16384,\"num_predict\":8,\"temperature\":0}}")
  case $o in *'"done":true'*) ;; *) echo "### $2 does not answer on port $1: $(printf %s "$o" | cut -c1-300)"; exit 1;; esac; }
arm() { # <port> <tag> <model>: rows 0 to LIMIT-1; three failed requests end it, since a full card fails or hangs every later one too
  local pid n; ( cd "$V" && LIMIT=$LIMIT OFFSET=0 THINK=false NUM_CTX=16384 TIMEOUT=${REQ_TIMEOUT:-300} exec python3 -u extbench.py http://127.0.0.1:$1 $2 "$3" ocrbench > log/$2.log 2>&1 ) & pid=$!
  while kill -0 $pid 2>/dev/null; do
    n=$(grep -c ' ERROR ' "$V/log/$2.log" 2>/dev/null); [ "${n:-0}" -lt 3 ] || { kill $pid; echo "### $2 stopped after $n failed requests: $(grep -m1 ' ERROR ' "$V/log/$2.log" | cut -c1-200)"; wait $pid; return 1; }
    sleep 5; done; wait $pid; }
echo "### JPEG-0426 start $(ts) $IMGF against $IMGP, rows 0-$((LIMIT-1))"
for m in $MODELS; do
  s=$(printf %s "$m" | tr '.:' '--'); one=$(GPU_FIT_PAD=14000 need_for "$m")
  case $m in *nvfp4*|*mxfp8*) one=$((MLX_LIMIT / 1048576 + 12288));; esac  # CUDA takes 3 GiB on top of the cap, and a full card hangs a request: leave 9 GiB
  if [ $((2 * one)) -le "${BOTH_MAX:-80000}" ]; then  # side by side where both fit on the card beside its other users
    wait_fit $((2 * one)) "jpeg $m, both arms"
    up jpeg0426-prod $IMGP $WANTP 11551 && up jpeg0426-fold $IMGF $WANTF 11552 || exit 1
    answers 11551 "$m"; answers 11552 "$m"
    arm 11551 jp0426p-$s "$m" & a=$!; arm 11552 jp0426f-$s "$m" & b=$!; wait $a; ra=$?; wait $b; rb=$?
  else
    wait_fit "$one" "jpeg $m, one arm at a time"
    up jpeg0426-prod $IMGP $WANTP 11551 || exit 1; answers 11551 "$m"; arm 11551 jp0426p-$s "$m"; ra=$?; down; [ $ra = 0 ] || exit 1
    wait_fit "$one" "jpeg $m, the fold's arm"
    up jpeg0426-fold $IMGF $WANTF 11552 || exit 1; answers 11552 "$m"; arm 11552 jp0426f-$s "$m"; rb=$?
  fi
  echo "### $m rc $ra $rb $(ts), load $(cut -d' ' -f1-3 /proc/loadavg)"; down
done
echo "### panics $(cat "$V"/log/jpeg0426-*.log | grep -ciE 'panic|SIGSEGV'), OOM $(cat "$V"/log/jpeg0426-*.log | grep -c 'out of memory')"
python3 "$(dirname "$0")/jpeg-table-0426.py" "$V" $MODELS > "$V/table.md"; rt=$?; cat "$V/table.md"
[ $rt = 0 ] || { echo "### JPEG-0426 FAILED: requests failed or a model was not measured $(ts)"; exit 1; }
echo "### JPEG-0426 DONE $(ts)"
