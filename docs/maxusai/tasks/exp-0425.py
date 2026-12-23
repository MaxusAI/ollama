#!/usr/bin/env python3
"""Run-local expectations for the v0.40.25 fold's canary: expectations.toml with cuda-0-40-21 and mlx-cuda-0-40-21
cloned to cuda-0-40-25 and mlx-cuda-0-40-25, and [poison.cuda-0-40-21] moved to [poison.cuda-0-40-25] so the canary
runs the qwen2.5vl probe. The fold's interim builds stamp 0.40.21-dynres-N (main's last tag is v0.40.21-dynres),
which cuda-0-40-21 claims with the previous pins, so the 0-40-21 tables are taken out of the copy; the clones carry
the b13494 / MLX 30cf178b pins and a version pattern admitting the interim stamp. The rows stay 0-40-21's until
measure_ladder.py says otherwise. As exp-0421.py, which moved the 0-40-19 pair for the v0.40.21 fold.
usage: exp-0425.py <expectations.toml> <out.toml> <stamp>"""
import re
import sys
import tomllib

src, dst, want = sys.argv[1:]
s = open(src).read()

# the 0-40-21 CUDA blocks run from [profiles.cuda-0-40-21] to the next profile that is not mlx-cuda-0-40-21
i = s.index('[profiles.cuda-0-40-21]')
j = len(s)
for m in re.finditer(r'^\[profiles\.([^\]]+)\]', s[i:], re.M):
    if m.group(1) not in ('cuda-0-40-21', 'mlx-cuda-0-40-21'):
        j = i + m.start()
        break
blk = s[i:j]
s = s[:i] + s[j:]
assert not re.search(r'^\[(profiles|expect)\.(mlx-)?cuda-0-40-21[\].]', s, re.M), 'a 0-40-21 CUDA table is left'
assert s.count('[poison.cuda-0-40-21]') == 1, 'no single [poison.cuda-0-40-21]'
s = s.replace('[poison.cuda-0-40-21]', '[poison.cuda-0-40-25]')

blk = blk.replace('cuda-0-40-21', 'cuda-0-40-25')
pattern = r"^(0\.40\.25-dynres(\.\d+)?|0\.40\.21-dynres)-\d+-g[0-9a-f]{7,40}$"
blk = re.sub(r"^version_pattern = '.*'$", lambda _: f"version_pattern = '{pattern}'", blk, flags=re.M)
assert blk.count('llama_cpp_build = "59b716523"') == 1
blk = blk.replace('llama_cpp_build = "59b716523"', 'llama_cpp_build = "22089e2be"')
assert blk.count('mlx_build = "6a4891e5bc7e26dbe992a552eeffc9f0e397e5e3"') == 2
blk = blk.replace('mlx_build = "6a4891e5bc7e26dbe992a552eeffc9f0e397e5e3"',
                  'mlx_build = "30cf178bb981dfe50d6a24ac9def412f16c1bce2"')
# qwen35's max is a flag now: the fork passes --image-max-tokens 4096 since b13494 (llama.cpp 489b7443e caps it at 2116
# otherwise), so both bounds log as custom, which is the default when a row has no custom_bounds line
blk, n = re.subn(r'^custom_bounds = \["min"\].*\n', '', blk, flags=re.M)
assert n == 1, n
s = s.rstrip('\n') + '\n\n' + blk
open(dst, 'w').write(s)

e = tomllib.loads(s)
for plat in ('cuda', 'mlx-cuda'):
    hits = [pid for pid, p in e['profiles'].items()
            if p['platform'] == plat and re.match(p['version_pattern'], want)]
    assert hits == [f'{plat}-0-40-25'], (plat, hits)
for pid in ('cuda-0-40-25', 'mlx-cuda-0-40-25'):
    assert e['profiles'][pid]['mlx_build'].startswith('30cf178b'), pid
assert e['profiles']['cuda-0-40-25']['llama_cpp_build'] == '22089e2be'
assert 'custom_bounds' not in e['expect']['cuda-0-40-25']['qwen35']
assert e['poison']['cuda-0-40-25']['model'] == 'qwen2.5vl:3b-q4_K_M'
print('run-local expectations:', dst, sorted(k for k in e['expect'] if k.endswith('0-40-25')))
