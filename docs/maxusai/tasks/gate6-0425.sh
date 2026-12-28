#!/bin/bash
# Gate 6 of the v0.40.25 fold on CUDA. It runs after the
# canary. Each arm is a cold container per model on GPU0 ($GATE_GPU) with production's env:
#   fold        (t0425f_, l0425f_)  sync-0.40.25-fold (b13494, MLX 30cf178b)
#   production  (t0425p_, l0425p_)  main-0.40.21-dynres-7-g4d6951b, the image production runs (the previous pin)
# Production is the previous fold plus two scheduler fixes, so one control isolates the llama.cpp move and the merge.
# 1. Think-off cells of gemma4:31b, 26b-a4b and e4b, both arms. Five compat patches were re-cut with the same lines, and
#    llama.cpp changed how mtmd reserves and caps images (489b7443e); the fork passes gemma4's budget explicitly, so the
#    image grids should not move.
# 2. Think-on, the full ladder (16384 -> 131072), on 26b-a4b then 31b, both arms: 9 commits touch the CUDA
#    flash-attention dispatch in this range.
# 3. Every score, response and thinking file is copied to $R/gate6-0425-files at the end: the vision-suite writes
#    them into the (scratch) worktree.
# As gate6-0421.sh (the same cell, restart hook and overhead). The GPU-fit helper comes from $GPU_FIT, the
# host values from $GATE_HOST_ENV.
set -u
# Host values (results directory, model-store volume, production's port and container, the gate GPU and CPUs) come from
# a private env file kept on the host, not in this public fork; gate-host.env.example names them.
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
for v in GATE_RUNS GATE_STORE_VOLUME GATE_GPU GATE_CPUS; do [ -n "${!v:-}" ] || { echo "### $GATE_HOST_ENV sets no $v"; exit 2; }; done
S=${S:?S=the fold task directory, holding the worktree at \$S/wt}; R=$GATE_RUNS
W=$S/wt; V=$W/docs/maxusai/vision-suite; VOL=$GATE_STORE_VOLUME
IMGF=maxusai/ollama:sync-0.40.25-fold; WANTF=${WANTF:?WANTF=the fold image stamp}
IMGP=maxusai/ollama:main-0.40.21-dynres-7-g4d6951b; WANTP=0.40.21-dynres-7-g4d6951b
# GPU_FIT: the host's GPU-fit helper (gpu_free, need_for, wait_fit), kept off the public fork, beside the results
GPU_FIT=${GPU_FIT:-$R/tools/gpu-fit.sh}; . "$GPU_FIT" || { echo "### no GPU-fit helper at $GPU_FIT"; exit 2; }; mkdir -p "$S/jitcache"
OVERHEAD=8589934592; CPUS=$GATE_CPUS
PENV=(-e OLLAMA_MLX_DRAFT_UNDER_GRAMMAR=0 -e OLLAMA_KV_CACHE_TYPE=f16 -e OLLAMA_FORMAT_TWO_PASS=1 -e OLLAMA_NOPRUNE=true -e OLLAMA_KV_CACHE_DISK_SIZE=0)
ts() { date '+%F %T'; }
CUR=""
cleanup() { [ -n "$CUR" ] && { docker logs "$CUR" >> "$R/$CUR-runner.log" 2>&1; docker rm -f "$CUR" >/dev/null 2>&1; CUR=""; }; }
trap 'cleanup' EXIT
trap 'echo "### GATE6-0425 INTERRUPTED $(ts)"; cleanup; trap - EXIT; exit 130' INT TERM
echo "### GATE6-0425 start $(ts) suite tree $(git -C $W rev-parse --short HEAD)"
for i in "$IMGF" "$IMGP"; do docker image inspect "$i" >/dev/null 2>&1 || { echo "### no image $i"; exit 2; }; done

# after the canary
until grep -q '### CANARY-0425 DONE\|### CANARY-0425 INTERRUPTED' $S/canary-0425.log 2>/dev/null; do sleep 300; done
echo "### canary finished $(ts): $(grep -E '^### CANARY-0425 (DONE|INTERRUPTED)' $S/canary-0425.log | tail -1)"

cell() { # <image> <want> <prefix> <think on|false> <model>
  local img=$1 want=$2 prefix=$3 think=$4 m=$5 port=11587 v="" i
  wait_fit "$(need_for "$m")" "$prefix $m"
  CUR=gate6-0425; docker rm -f "$CUR" >/dev/null 2>&1
  docker run -d --name "$CUR" --gpus "\"device=$GATE_GPU\"" --cpuset-cpus $CPUS -v $VOL:/root/.ollama -v "$S/jitcache:/jitcache" \
    -e CUDA_CACHE_PATH=/jitcache/nv "${PENV[@]}" -p 127.0.0.1:$port:11434 -e OLLAMA_HOST=0.0.0.0:11434 \
    -e OLLAMA_MAX_LOADED_MODELS=1 -e OLLAMA_GPU_OVERHEAD=$OVERHEAD "$img" >/dev/null || { echo "### $CUR did not start"; return 1; }
  for i in $(seq 1 90); do v=$(curl -sf --max-time 3 http://127.0.0.1:$port/api/version | sed -n 's/.*"version":"\([^"]*\)".*/\1/p'); [ -n "$v" ] && break; sleep 2; done
  [ "$v" = "$want" ] || { echo "### $CUR serves '${v:-nothing}', not $want"; cleanup; return 1; }
  printf '#!/bin/sh\ndocker restart %s >/dev/null 2>&1\nfor i in $(seq 1 90); do curl -sf --max-time 5 http://127.0.0.1:%s/api/version >/dev/null 2>&1 && exit 0; sleep 2; done\nexit 1\n' "$CUR" "$port" > "$R/restart_$CUR.sh"; chmod +x "$R/restart_$CUR.sh"
  echo "### $prefix $m think=$think start $(ts) on $img serving $v, GPU0 free $(gpu_free) MiB, load $(cut -d' ' -f1-3 /proc/loadavg)"
  if [ "$think" = on ]; then
    ( cd "$V" && RESTART_CMD="$R/restart_$CUR.sh" TAG_PREFIX="$prefix" THINK_MODES="on" MODELS="$m" ./run_engine_compare.sh http://127.0.0.1:$port >> "$R/${prefix}thinkon.log" 2>&1 )
  else
    ( cd "$V" && RESTART_CMD="$R/restart_$CUR.sh" TAG_PREFIX="$prefix" CTX_START=8192 CTX_MAX=65536 THINK_MODES="false" MODELS="$m" ./run_engine_compare.sh http://127.0.0.1:$port >> "$R/${prefix}thinkfalse.log" 2>&1 )
  fi
  local lf="$R/${prefix}think$think.log"
  echo "### $prefix $m think=$think end $(ts): suites $(grep -c 'SUITE DONE' "$lf"), NOT CONVERGED $(grep -c '^##### NOT CONVERGED' "$lf"), errors $(grep -c '^ERROR' "$lf"), launches $(docker logs "$CUR" 2>&1 | grep -oE ' -b [0-9]+ -ub [0-9]+' | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
  cleanup
}
# 1. think-off, both arms per model
for m in gemma4:31b-it-q4_K_M gemma4:26b-a4b-it-q4_K_M gemma4:e4b-it-q4_K_M; do
  cell "$IMGF" "$WANTF" t0425f_ false "$m"
  cell "$IMGP" "$WANTP" t0425p_ false "$m"
done
echo "### THINK-OFF-0425 DONE $(ts)"
# 2. think-on, the full ladder, both arms per model
for m in gemma4:26b-a4b-it-q4_K_M gemma4:31b-it-q4_K_M; do
  cell "$IMGF" "$WANTF" l0425f_ on "$m"
  cell "$IMGP" "$WANTP" l0425p_ on "$m"
done
# NOT CONVERGED lines are one per ladder, not per test; count tests from the logs afterwards
echo "### NOT CONVERGED lines, fold: $(grep '^##### NOT CONVERGED' $R/l0425f_thinkon.log 2>/dev/null | grep -vc standing) / production: $(grep '^##### NOT CONVERGED' $R/l0425p_thinkon.log 2>/dev/null | grep -vc standing)"
# 3. keep the cells off scratch
mkdir -p "$R/gate6-0425-files" && cp -p "$V"/*_[tl]0425[fp]_* "$R/gate6-0425-files/" 2>/dev/null
echo "### cells kept: $(ls "$R/gate6-0425-files" | wc -l) files in $R/gate6-0425-files"
echo "### GATE6-0425 DONE $(ts)"
