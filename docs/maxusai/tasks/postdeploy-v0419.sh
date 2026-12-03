#!/bin/bash
# Production's own preflight after the v0.40.19-dynres deploy (deploy-v0419.sh), on both CUDA platforms, against the
# cuda-0-40-19 / mlx-cuda-0-40-19 profiles this deploy commits. EXP is a copy of that expectations.toml; the harness is
# the tag's (T). cuda-0-40-19 records a poison expectation, so this is the first CUDA preflight since cuda-dynres-903
# that runs the qwen2.5vl overflow probe instead of skipping it. Then: unload, the KV cache type the runners
# allocated, the two-pass setting, cudaMemcpy errors and OOMs. v0.40.13's deploy never ran this step (#506).
# Host values come from a private env file kept on the host, not in this public fork; gate-host.env.example names
# them.
set -u
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
for v in GATE_RUNS GATE_STORE_VOLUME GATE_PROD_PORT GATE_GPU; do [ -n "${!v:-}" ] || { echo "### $GATE_HOST_ENV sets no $v"; exit 2; }; done
S=${S:?S=the fold task directory}; R=$GATE_RUNS; T=${T:-$S/wt-tag}; EXP=${EXP:?EXP=the expectations file to read}
IMG=${IMG:-maxusai/ollama:v0.40.19-dynres}; WANT=${WANT:-0.40.19-dynres-0-gc59b254}; NEW=ollama-$WANT
H=http://127.0.0.1:$GATE_PROD_PORT; RUN=prod-g${WANT##*-g}
STORE=$(docker volume inspect "$GATE_STORE_VOLUME" --format '{{.Options.device}}')
GPU_FIT=${GPU_FIT:-$R/tools/gpu-fit.sh}; . "$GPU_FIT" || { echo "### no GPU-fit helper at $GPU_FIT"; exit 2; }
ts() { date '+%F %T'; }
echo "### POSTDEPLOY-V0419 start $(ts)"
v=$(curl -sf --max-time 5 "$H/api/version" | sed -n 's/.*"version":"\([^"]*\)".*/\1/p')
[ "$v" = "$WANT" ] || { echo "### production answers '${v:-nothing}', not $WANT"; exit 2; }
wait_fit "$(need_for nemotron3:33b-q8)" "post-deploy preflight"
python3 "$T/docs/maxusai/tools/host_profile.py" --out "$R/hp-cuda-0419-$RUN" --label "$(head -1 ~/.config/collab/identity)" \
  --fs models="$STORE/models" --ollama "$H" > "$R/hp-cuda-0419-$RUN.log" 2>&1 \
  && echo "### host profile: $R/hp-cuda-0419-$RUN/host-profile.json" || echo "### host profile capture FAILED"
prc=0
for plat in cuda mlx-cuda; do
  ( cd "$T/docs/maxusai/vision-suite/preflight" && ./preflight.py --host "$H" --platform $plat --image-tag "$IMG" \
      --container "$NEW" --expectations "$EXP" --out "$R/preflight-$plat-0419-$RUN.json" > "$R/preflight-$plat-0419-$RUN.log" 2>&1 )
  r=$?; [ $r -ne 0 ] && prc=$r
  echo "### PREFLIGHT $plat rc=$r $(ts): $(grep -E 'PASS=|FAIL=|ERROR=' "$R/preflight-$plat-0419-$RUN.log" | tail -1 | tr -s ' ') $(grep -oE '(ERR|FAIL) +[a-z_]+ \[[a-z0-9_]+\][^:]*: [^ ]+' "$R/preflight-$plat-0419-$RUN.log" | tr '\n' ';')"
  echo "### poison_probe ($plat): $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print([(r["status"], r["summary"][:120]) for r in d["results"] if r["check"]=="poison_probe"])' "$R/preflight-$plat-0419-$RUN.json" 2>/dev/null)"
done
for m in $(curl -s --max-time 5 "$H/api/ps" | python3 -c 'import json,sys; print(" ".join(m["name"] for m in json.load(sys.stdin).get("models",[])))'); do
  curl -s --max-time 120 "$H/api/generate" -d "{\"model\":\"$m\",\"keep_alive\":0}" >/dev/null; echo "### unloaded $m"; done
echo "### KV allocations: $(docker logs "$NEW" 2>&1 | grep -oE 'K \([a-z0-9_]+\)' | sort | uniq -c | tr -s ' ' | tr '\n' ' ')"
echo "### two-pass in config: $(docker logs "$NEW" 2>&1 | grep -oE 'OLLAMA_FORMAT_TWO_PASS:[a-z0-9]+' | head -1)"
echo "### cudaMemcpy errors: $(docker logs "$NEW" 2>&1 | grep -c 'cudaMemcpy'); OOMs: $(docker logs "$NEW" 2>&1 | grep -ciE 'out of memory'); panics: $(docker logs "$NEW" 2>&1 | grep -c 'panic')"
echo "### POSTDEPLOY-V0419 DONE preflight rc=$prc $(ts)"
exit $prc
