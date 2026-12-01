# Sourced by the v0.40.19 fold's GPU cells (canary-0419.sh, gate6-0419.sh). It replaces gpu-fit-0350.sh, which lived
# in a scratch directory that a clean-up removed; this copy is checked in so the gates cannot lose it again.
#   gpu_free            free MiB on $GPU_FIT_DEV (default 0)
#   gpu_procs           compute processes on $GPU_FIT_DEV
#   need_for <model>    MiB a cold cell of <model> needs: the manifest's blob total plus $GPU_FIT_PAD. The pad, 21000
#                       MiB, is what the earlier helper charged on top of the weights (gemma4:26b-a4b-it-q4_K_M 17154
#                       -> 38195, gemma4:31b-it-q4_K_M 18948 -> 39936): 8 GiB OLLAMA_GPU_OVERHEAD plus KV and compute
#                       at the ladder's top rung.
#   wait_fit <MiB> <label>  blocks until the GPU has <MiB> free and its process count has held for 3 minutes, so a
#                       peer job that is still loading does not get its memory counted as free.
GPU_FIT_DEV=${GPU_FIT_DEV:-0}
GPU_FIT_PAD=${GPU_FIT_PAD:-21000}
GPU_FIT_STORE=${GPU_FIT_STORE:-$(docker volume inspect ollama_store_8tb --format '{{.Options.device}}' 2>/dev/null)}

gpu_free() { nvidia-smi -i "$GPU_FIT_DEV" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }
gpu_procs() {
  local bus
  bus=$(nvidia-smi -i "$GPU_FIT_DEV" --query-gpu=pci.bus_id --format=csv,noheader)
  nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader | grep -c "$bus"
}

need_for() { # <name:tag> of the default library namespace
  local name=${1%%:*} tag=${1#*:} m
  m=$GPU_FIT_STORE/models/manifests/registry.ollama.ai/library/$name/$tag
  python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
print(sum(l["size"] for l in d["layers"]) // (1 << 20) + int(sys.argv[2]))' "$m" "$GPU_FIT_PAD" 2>/dev/null \
    || { echo "need_for: no manifest for $1 at $m" >&2; echo 60000; }
}

wait_fit() { # <MiB> <label>
  local need=$1 label=$2 start held=0 procs last=-1 free
  start=$(date +%s)
  while :; do
    free=$(gpu_free); procs=$(gpu_procs)
    if [ "$free" -ge "$need" ] && [ "$procs" = "$last" ]; then
      held=$((held + 1))
    else
      held=0
    fi
    last=$procs
    if [ "$held" -ge 3 ]; then
      echo "### GPU$GPU_FIT_DEV free $free MiB >= $need for $label, held 3 min at $procs GPU$GPU_FIT_DEV processes (waited $(( ($(date +%s) - start) / 60 )) min) $(date '+%F %T')"
      return 0
    fi
    [ "$held" = 0 ] && [ "$free" -lt "$need" ] && [ $(( ($(date +%s) - start) % 900 )) -lt 60 ] \
      && echo "### waiting: GPU$GPU_FIT_DEV free $free MiB < $need for $label ($procs processes) $(date '+%F %T')"
    sleep 60
  done
}
