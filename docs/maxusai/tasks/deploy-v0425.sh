#!/bin/bash
# Deploy the v0.40.25 fold to the CUDA host's production container. Only on the maintainer's word. One setting changes
# on purpose: ADD_ENV, by default OLLAMA_KV_CACHE_DISK_SIZE=0, which keeps MLX's disk conversation cache off (v0.40.22
# writes conversations to disk by default). As deploy-main536.sh otherwise:
#   1 mirror the live container: every docker-run setting is read from `docker inspect` of OLD, environment included
#     (only what the container adds to its image's env), and a setting this script does not know how to carry stops
#     it before anything changes;
#   2 wait for production to be idle: no generate/chat/embed request in its log for 15 minutes and nothing loaded
#     (at most MAXWAIT seconds, then stop without touching it);
#   3 stop OLD (kept, for rollback), start NEW from IMG under the name ollama-<stamp>;
#   4 health: /api/version answers WANT, the container runs, it sees as many GPUs as OLD did, and its docker config
#     equals OLD's except for the name, the image and ADD_ENV (environment compared as a set). Any failure rolls back: NEW
#     removed, OLD started and checked.
# Host values (production's port and container pattern, the results directory) come from a private env file kept on
# the host, not in this public fork; gate-host.env.example names them.
set -u
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
for v in GATE_RUNS GATE_PROD_PORT GATE_PROD_CONTAINER_RE; do [ -n "${!v:-}" ] || { echo "### $GATE_HOST_ENV sets no $v"; exit 2; }; done
S=${S:?S=the deploy task directory}; R=$GATE_RUNS
IMG=${IMG:?IMG=the swapped image}; WANT=${WANT:?WANT=its stamp, 0.40.25-dynres-N-gSHA}; NEW=ollama-$WANT
[[ $WANT =~ ^0\.40\.25-dynres-[0-9]+-g[0-9a-f]{7,40}$ ]] || { echo "### WANT=$WANT is not a v0.40.25-dynres-N-gSHA stamp"; exit 2; }
ADD_ENV=${ADD_ENV-OLLAMA_KV_CACHE_DISK_SIZE=0}   # space-separated NAME=value; empty adds nothing
MAXWAIT=${MAXWAIT:-21600}; H=http://127.0.0.1:$GATE_PROD_PORT
ts() { date '+%F %T'; }
die() { echo "### DEPLOY-V0425 FAILED $(ts): $*"; exit 1; }
ver() { curl -sf --max-time 5 "$H/api/version" | sed -n 's/.*"version":"\([^"]*\)".*/\1/p'; }
echo "### DEPLOY-V0425 start $(ts): $IMG as $NEW on :$GATE_PROD_PORT"

# 0. what is live, and is the image the one we mean
mapfile -t live < <(docker ps --format '{{.Names}}' | grep -E "$GATE_PROD_CONTAINER_RE")
[ ${#live[@]} -eq 1 ] || die "expected one running production container, found ${#live[@]}: ${live[*]:-none}"
OLD=${OLD:-${live[0]}}
[ "$OLD" != "$NEW" ] || die "$NEW is already live"
docker container inspect "$NEW" >/dev/null 2>&1 && die "a container named $NEW already exists"
OLDV=$(ver); [ -n "$OLDV" ] || die "production does not answer on :$GATE_PROD_PORT"
[ "ollama-$OLDV" = "$OLD" ] || die "production answers $OLDV but the container is $OLD"
v=$(docker run --rm --entrypoint /bin/ollama "$IMG" --version 2>&1 | tail -1 | sed 's/.* //')
[ "$v" = "$WANT" ] || die "$IMG stamps '$v', not $WANT"
echo "### OLD $OLD (image $(docker inspect "$OLD" --format '{{.Config.Image}} {{.Image}}' | cut -c1-60)), NEW image $(docker image inspect "$IMG" --format '{{.Id}}' | cut -c8-19) stamps $v"

# 1. mirror OLD
docker inspect "$OLD" > "$S/deploy-v0425-old-inspect.json"
mirror() { # <container> <new name> [NAME=value ...]: NUL-separated docker-run args reproducing <container>'s settings
python3 - "$@" <<'EOF'
import json, subprocess, sys
name, new, *add = sys.argv[1:]
d = json.loads(subprocess.check_output(['docker', 'inspect', name]))[0]
c, h = d['Config'], d['HostConfig']
ic = json.loads(subprocess.check_output(['docker', 'image', 'inspect', d['Image'], '--format', '{{json .Config}}']))
a = ['--name', new]
rp = h['RestartPolicy']
if rp['Name'] not in ('', 'no'):
    a += ['--restart', rp['Name'] + (f":{rp['MaximumRetryCount']}" if rp['Name'] == 'on-failure' and rp['MaximumRetryCount'] else '')]
for b in h.get('Binds') or []:
    a += ['-v', b]
for cport, binds in sorted((h.get('PortBindings') or {}).items()):
    port, proto = cport.split('/')
    for bd in binds:
        a += ['-p', (bd['HostIp'] + ':' if bd['HostIp'] else '') + f"{bd['HostPort']}:{port}" + ('' if proto == 'tcp' else '/' + proto)]
if h.get('Runtime') not in (None, '', 'runc'):
    a += ['--runtime', h['Runtime']]
for dr in h.get('DeviceRequests') or []:
    assert dr['Capabilities'] == [['gpu']] and not dr['Driver'] and not dr['Options'], dr
    a += ['--gpus', 'all' if dr['Count'] == -1 else ('"device=' + ','.join(dr['DeviceIDs']) + '"' if dr['DeviceIDs'] else str(dr['Count']))]
lc = h['LogConfig']
a += ['--log-driver', lc['Type']] + [x for k, v in sorted(lc['Config'].items()) for x in ('--log-opt', f'{k}={v}')]
if h.get('NetworkMode') not in ('bridge', 'default'):
    a += ['--network', h['NetworkMode']]
if h.get('ShmSize') not in (None, 0, 67108864):
    a += ['--shm-size', str(h['ShmSize'])]
if h.get('CpusetCpus'):
    a += ['--cpuset-cpus', h['CpusetCpus']]
# sorted: docker does not keep the order of -e variables. The first attempt of this deploy rolled back on 2026-12-17
# because NEW listed OLLAMA_MLX_DRAFT_UNDER_GRAMMAR last; 2 of the 13 containers created with these -e arguments that
# morning reordered them. The order means nothing while every name is set once, which is asserted.
keys = [e.split('=', 1)[0] for e in c['Env'] + add]
assert len(keys) == len(set(keys)), keys
for e in sorted([e for e in c['Env'] if e not in (ic.get('Env') or [])] + add):
    a += ['-e', e]
# what this mirror does not carry must be unset, or it stops here
for k in ('Privileged', 'CapAdd', 'CapDrop', 'Devices', 'Tmpfs', 'ExtraHosts', 'Ulimits', 'SecurityOpt', 'CpusetMems',
          'Memory', 'MemorySwap', 'NanoCpus', 'CpuShares', 'CpuQuota', 'Init', 'VolumesFrom', 'Links', 'Dns', 'GroupAdd',
          'PidMode', 'UsernsMode', 'Sysctls', 'OomScoreAdj', 'ReadonlyRootfs', 'Mounts', 'VolumeDriver'):
    assert h.get(k) in (None, False, [], {}, '', 0), (k, h.get(k))
assert h.get('IpcMode') in ('private', ''), h.get('IpcMode')
assert all(m['Type'] == 'volume' for m in d['Mounts']) and len(d['Mounts']) == len(h.get('Binds') or []), d['Mounts']
assert c['Entrypoint'] == ic.get('Entrypoint') and c['Cmd'] == ic.get('Cmd'), (c['Entrypoint'], c['Cmd'])
assert not c.get('User') and not c.get('WorkingDir'), (c.get('User'), c.get('WorkingDir'))
assert set((c.get('Labels') or {}).items()) <= set((ic.get('Labels') or {}).items()), c.get('Labels')
sys.stdout.write('\0'.join(a))
EOF
}
mapfile -d '' ARGS < <(mirror "$OLD" "$NEW" $ADD_ENV) ; [ ${#ARGS[@]} -gt 2 ] || die "could not mirror $OLD (see the assertion above)"
printf '%q ' docker run -d "${ARGS[@]}" "$IMG" > "$S/deploy-v0425.run"; echo >> "$S/deploy-v0425.run"
echo "### mirrored: $(cat "$S/deploy-v0425.run")"
gpus() { # distinct GPUs in <container>'s "inference compute" lines since its last start
  docker logs --since "$(docker inspect -f '{{.State.StartedAt}}' "$1")" "$1" 2>&1 | grep 'msg="inference compute"' \
    | grep -oE 'pci_id=[0-9a-fA-F:.]+' | sort -u | wc -l; }
GPUS_OLD=$(gpus "$OLD")
[ "$GPUS_OLD" -ge 1 ] || die "cannot read OLD's GPUs from its log"
echo "### OLD sees $GPUS_OLD GPUs"

# 2. wait for an idle production
idle() { [ "$(docker logs --since 15m "$OLD" 2>&1 | grep -cE '"/api/(generate|chat|embed|embeddings)"|"/v1/(chat|completions|embeddings)')" = 0 ] \
  && [ "$(curl -s --max-time 5 "$H/api/ps" | python3 -c 'import json,sys; print(len(json.load(sys.stdin).get("models",[])))' 2>/dev/null)" = 0 ]; }
t0=$(date +%s)
until idle; do
  [ $(( $(date +%s) - t0 )) -ge "$MAXWAIT" ] && { echo "### DEPLOY-V0425 NOT RUN $(ts): production not idle within $MAXWAIT s; nothing changed"; exit 3; }
  [ $(( ($(date +%s) - t0) % 1800 )) -lt 60 ] && echo "### waiting for production to be idle 15 min with nothing loaded $(ts)"
  sleep 60
done
echo "### production idle $(ts): no requests for 15 min, nothing loaded"

# 3. swap
rollback() {
  echo "### ROLLBACK $(ts): $*"
  docker logs "$NEW" > "$S/deploy-v0425-new-failed.log" 2>&1; docker rm -f "$NEW" >/dev/null 2>&1
  docker start "$OLD" >/dev/null || { echo "### DEPLOY-V0425 FAILED, ROLLBACK FAILED $(ts): $OLD did not start"; exit 9; }
  for i in $(seq 1 90); do [ "$(ver)" = "$OLDV" ] && break; sleep 2; done
  [ "$(ver)" = "$OLDV" ] && echo "### rolled back: production answers $OLDV again" || echo "### ROLLBACK INCOMPLETE: production answers '$(ver)'"
  echo "### DEPLOY-V0425 FAILED $(ts) (rolled back)"; exit 1; }
docker stop -t 30 "$OLD" >/dev/null || die "could not stop $OLD"
echo "### stopped $OLD $(ts)"
docker run -d "${ARGS[@]}" "$IMG" >/dev/null || rollback "docker run failed"
for i in $(seq 1 150); do [ "$(ver)" = "$WANT" ] && break; sleep 2; done
[ "$(ver)" = "$WANT" ] || rollback "production answers '$(ver)', not $WANT, after 300 s"
[ "$(docker inspect "$NEW" --format '{{.State.Status}}')" = running ] || rollback "$NEW is not running"
GPUS_NEW=$(gpus "$NEW")
[ "$GPUS_NEW" = "$GPUS_OLD" ] || rollback "$NEW sees $GPUS_NEW GPUs, OLD saw $GPUS_OLD"
mapfile -d '' ARGS2 < <(mirror "$NEW" "$NEW")
[ "$(printf '%s\n' "${ARGS2[@]}")" = "$(printf '%s\n' "${ARGS[@]}")" ] || rollback "NEW's docker config differs from OLD's: $(diff <(printf '%s\n' "${ARGS[@]}") <(printf '%s\n' "${ARGS2[@]}") | tr '\n' ' ')"
docker inspect "$NEW" > "$S/deploy-v0425-new-inspect.json"
echo "### NEW $NEW up $(ts): answers $WANT, $GPUS_NEW GPUs, docker config equal to OLD's plus ${ADD_ENV:-nothing}"
echo "### $(docker logs "$NEW" 2>&1 | grep 'inference compute' | sed 's/.*inference compute//' | tr -s ' ' | tr '\n' ';')"
echo "### rollback: docker rm -f $NEW && docker start $OLD"
echo "### DEPLOY-V0425 DONE $(ts)"
