#!/usr/bin/env python3
"""Run-local expectations for the v0.40.26 fold's canary: expectations.toml with cuda-0-40-25 and mlx-cuda-0-40-25
moved to cuda-0-40-26 and mlx-cuda-0-40-26, and [poison.cuda-0-40-25] to [poison.cuda-0-40-26] so the canary runs the
qwen2.5vl probe. The fold's interim builds stamp 0.40.25-dynres-N (main's last tag is v0.40.25-dynres), which
cuda-0-40-25 claims with the previous llama.cpp pin, so the 0-40-25 tables are taken out of the copy; the moved ones
carry b13665 (MLX stays at 30cf178b) and a version pattern admitting the interim stamp. The rows stay 0-40-25's until
measure_ladder.py says otherwise. As exp-0425.py, which moved the 0-40-21 pair for the v0.40.25 fold.
usage: exp-0426.py <expectations.toml> <out.toml> <stamp>"""
import re
import sys
import tomllib

src, dst, want = sys.argv[1:]
s = open(src).read()

# the 0-40-25 CUDA blocks run from [profiles.cuda-0-40-25] to the next profile that is not mlx-cuda-0-40-25
i = s.index('[profiles.cuda-0-40-25]')
j = len(s)
for m in re.finditer(r'^\[profiles\.([^\]]+)\]', s[i:], re.M):
    if m.group(1) not in ('cuda-0-40-25', 'mlx-cuda-0-40-25'):
        j = i + m.start()
        break
blk = s[i:j]
s = s[:i] + s[j:]
assert not re.search(r'^\[(profiles|expect)\.(mlx-)?cuda-0-40-25[\].]', s, re.M), 'a 0-40-25 CUDA table is left'
assert len(re.findall(r'^\[poison\.cuda-0-40-25\]', s, re.M)) == 1, 'no single [poison.cuda-0-40-25]'
s = re.sub(r'^\[poison\.cuda-0-40-25\]', '[poison.cuda-0-40-26]', s, flags=re.M)

blk = blk.replace('cuda-0-40-25', 'cuda-0-40-26')
pattern = r"^(0\.40\.26-dynres(\.\d+)?|0\.40\.25-dynres)-\d+-g[0-9a-f]{7,40}$"
blk, n = re.subn(r"^version_pattern = '.*'$", lambda _: f"version_pattern = '{pattern}'", blk, flags=re.M)
assert n == 2, n
assert blk.count('llama_cpp_build = "22089e2be"') == 1
blk = blk.replace('llama_cpp_build = "22089e2be"', 'llama_cpp_build = "868803eb5"')
s = s.rstrip('\n') + '\n\n' + blk
open(dst, 'w').write(s)

e = tomllib.loads(s)
for plat in ('cuda', 'mlx-cuda'):
    hits = [pid for pid, p in e['profiles'].items()
            if p['platform'] == plat and re.match(p['version_pattern'], want)]
    assert hits == [f'{plat}-0-40-26'], (plat, hits)
for pid in ('cuda-0-40-26', 'mlx-cuda-0-40-26'):
    assert e['profiles'][pid]['mlx_build'] == '30cf178bb981dfe50d6a24ac9def412f16c1bce2', pid
assert e['profiles']['cuda-0-40-26']['llama_cpp_build'] == '868803eb5'
assert e['poison']['cuda-0-40-26']['model'] == 'qwen2.5vl:3b-q4_K_M'
print('run-local expectations:', dst, sorted(k for k in e['expect'] if k.endswith('0-40-26')))
