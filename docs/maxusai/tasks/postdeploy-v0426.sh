#!/bin/bash
# Production's own preflight after the v0.40.26-dynres deploy (deploy-v0426.sh), on both CUDA platforms, against the
# tag's cuda-0-40-26 / mlx-cuda-0-40-26 profiles (EXP, a copy of the tag's expectations.toml); the harness is the tag's
# (T). As postdeploy-main536.sh, then one 3840x2160 page on qwen3-vl:4b-thinking (IMGFILE), which no profile covers: #543 changed
# its image maximum. Then: unload, the KV cache type the runners allocated, the two-pass and disk-cache settings,
# cudaMemcpy errors and OOMs.
# Host values come from a private env file kept on the host, not in this public fork; gate-host.env.example names
# them.
set -u
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
for v in GATE_RUNS GATE_STORE_VOLUME GATE_PROD_PORT GATE_GPU; do [ -n "${!v:-}" ] || { echo "### $GATE_HOST_ENV sets no $v"; exit 2; }; done
S=${S:?S=the deploy task directory}; R=$GATE_RUNS; T=${T:-$S/wt-tag}; EXP=${EXP:?EXP=the expectations file to read}
IMG=${IMG:?IMG=the deployed image}; WANT=${WANT:?WANT=its stamp, 0.40.26-dynres-0-gSHA}; NEW=ollama-$WANT
H=http://127.0.0.1:$GATE_PROD_PORT; RUN=prod-g${WANT##*-g}
STORE=$(docker volume inspect "$GATE_STORE_VOLUME" --format '{{.Options.device}}')
GPU_FIT=${GPU_FIT:-$R/tools/gpu-fit.sh}; . "$GPU_FIT" || { echo "### no GPU-fit helper at $GPU_FIT"; exit 2; }
ts() { date '+%F %T'; }
echo "### POSTDEPLOY-V0426 start $(ts)"
v=$(curl -sf --max-time 5 "$H/api/version" | sed -n 's/.*"version":"\([^"]*\)".*/\1/p')
[ "$v" = "$WANT" ] || { echo "### production answers '${v:-nothing}', not $WANT"; exit 2; }
wait_fit "$(need_for nemotron3:33b-q8)" "post-deploy preflight"
python3 "$T/docs/maxusai/tools/host_profile.py" --out "$R/hp-cuda-0426-$RUN" --label "$(head -1 ~/.config/collab/identity)" \
  --fs models="$STORE/models" --ollama "$H" > "$R/hp-cuda-0426-$RUN.log" 2>&1 \
  && echo "### host profile: $R/hp-cuda-0426-$RUN/host-profile.json" || echo "### host profile capture FAILED"
prc=0
for plat in cuda mlx-cuda; do
  ( cd "$T/docs/maxusai/vision-suite/preflight" && ./preflight.py --host "$H" --platform $plat --image-tag "$IMG" \
      --container "$NEW" --expectations "$EXP" --out "$R/preflight-$plat-0426-$RUN.json" > "$R/preflight-$plat-0426-$RUN.log" 2>&1 )
  r=$?; [ $r -ne 0 ] && prc=$r
  echo "### PREFLIGHT $plat rc=$r $(ts): $(grep -E 'PASS=|FAIL=|ERROR=' "$R/preflight-$plat-0426-$RUN.log" | tail -1 | tr -s ' ') $(grep -oE '(ERR|FAIL) +[a-z_]+ \[[a-z0-9_]+\][^:]*: [^ ]+' "$R/preflight-$plat-0426-$RUN.log" | tr '\n' ';')"
  echo "### poison_probe ($plat): $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print([(r["status"], r["summary"][:120]) for r in d["results"] if r["check"]=="poison_probe"])' "$R/preflight-$plat-0426-$RUN.json" 2>/dev/null)"
done
if [ -n "${IMGFILE:-}" ]; then
  python3 - "$H" "$IMGFILE" <<'EOF' || prc=1
import base64, json, sys, urllib.request
h, f = sys.argv[1:]; m = "qwen3-vl:4b-thinking-q4_K_M"
b = dict(model=m, prompt="Read every code on this page, one per line.", images=[base64.b64encode(open(f, "rb").read()).decode()], stream=False,
         options=dict(num_ctx=16384, num_predict=64, temperature=0))
r = json.load(urllib.request.urlopen(urllib.request.Request(h + "/api/generate", json.dumps(b).encode()), timeout=900))
n = r["prompt_eval_count"]; ok = 8160 <= n <= 8260 and r["eval_count"] > 0
print(f"### qwen3-vl: {'ok' if ok else 'FAIL'}, prompt {n} tokens for one 4K page (8,160 are the image's; the old cap gives about 4,100), {r['eval_count']} generated")
sys.exit(0 if ok else 1)
EOF
fi
for m in $(curl -s --max-time 5 "$H/api/ps" | python3 -c 'import json,sys; print(" ".join(m["name"] for m in json.load(sys.stdin).get("models",[])))'); do
  curl -s --max-time 120 "$H/api/generate" -d "{\"model\":\"$m\",\"keep_alive\":0}" >/dev/null; echo "### unloaded $m"; done
echo "### KV allocations: $(docker logs "$NEW" 2>&1 | grep -oE 'K \([a-z0-9_]+\)' | sort | uniq -c | tr -s ' ' | tr '\n' ' ')"
echo "### two-pass in config: $(docker logs "$NEW" 2>&1 | grep -oE 'OLLAMA_FORMAT_TWO_PASS:[a-z0-9]+' | head -1)"
echo "### disk cache setting: $(docker exec "$NEW" env | grep OLLAMA_KV_CACHE_DISK_SIZE); files written: $(docker exec "$NEW" sh -c 'find / -xdev -path "*kv*cache*" -type f 2>/dev/null | wc -l')"
echo "### cudaMemcpy errors: $(docker logs "$NEW" 2>&1 | grep -c 'cudaMemcpy'); OOMs: $(docker logs "$NEW" 2>&1 | grep -ciE 'out of memory'); panics: $(docker logs "$NEW" 2>&1 | grep -c 'panic')"
echo "### POSTDEPLOY-V0426 DONE preflight rc=$prc $(ts)"
exit $prc
