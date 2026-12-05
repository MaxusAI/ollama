#!/usr/bin/env python3
"""Run-local expectations for the v0.40.21 fold's canary: expectations.toml with cuda-0-40-19 and mlx-cuda-0-40-19
cloned to cuda-0-40-21 and mlx-cuda-0-40-21, and [poison.cuda-0-40-19] moved to [poison.cuda-0-40-21] so the canary
runs the qwen2.5vl probe. The fold's interim builds stamp 0.40.19-dynres-N (main's last tag is v0.40.19-dynres),
which cuda-0-40-19 claims with the b12734 / MLX fc344c98 pins, so the 0-40-19 tables are taken out of the copy; the
clones carry the b12973 / MLX 6a4891e5 pins and a version pattern admitting the interim stamp. The rows stay
0-40-19's until measure_ladder.py says otherwise. As exp-0419.py, which moved the 0-40-13 pair for the v0.40.19 fold.
usage: exp-0421.py <expectations.toml> <out.toml> <stamp>"""
import re
import sys
import tomllib

src, dst, want = sys.argv[1:]
s = open(src).read()

# the 0-40-19 CUDA blocks run from [profiles.cuda-0-40-19] to the next profile that is not mlx-cuda-0-40-19
i = s.index('[profiles.cuda-0-40-19]')
j = len(s)
for m in re.finditer(r'^\[profiles\.([^\]]+)\]', s[i:], re.M):
    if m.group(1) not in ('cuda-0-40-19', 'mlx-cuda-0-40-19'):
        j = i + m.start()
        break
blk = s[i:j]
s = s[:i] + s[j:]
assert not re.search(r'^\[(profiles|expect)\.(mlx-)?cuda-0-40-19[\].]', s, re.M), 'a 0-40-19 CUDA table is left'
assert s.count('[poison.cuda-0-40-19]') == 1, 'no single [poison.cuda-0-40-19]'
s = s.replace('[poison.cuda-0-40-19]', '[poison.cuda-0-40-21]')

blk = blk.replace('cuda-0-40-19', 'cuda-0-40-21')
pattern = r"^(0\.40\.21-dynres(\.\d+)?|0\.40\.19-dynres)-\d+-g[0-9a-f]{7,40}$"
blk = re.sub(r"^version_pattern = '.*'$", lambda _: f"version_pattern = '{pattern}'", blk, flags=re.M)
assert blk.count('llama_cpp_build = "52f6e0247"') == 1
blk = blk.replace('llama_cpp_build = "52f6e0247"', 'llama_cpp_build = "59b716523"')
assert blk.count('mlx_build = "fc344c986c4169d99f76b5d95ae6b4a58a359a63"') == 2
blk = blk.replace('mlx_build = "fc344c986c4169d99f76b5d95ae6b4a58a359a63"',
                  'mlx_build = "6a4891e5bc7e26dbe992a552eeffc9f0e397e5e3"')
s = s.rstrip('\n') + '\n\n' + blk
open(dst, 'w').write(s)

e = tomllib.loads(s)
for plat in ('cuda', 'mlx-cuda'):
    hits = [pid for pid, p in e['profiles'].items()
            if p['platform'] == plat and re.match(p['version_pattern'], want)]
    assert hits == [f'{plat}-0-40-21'], (plat, hits)
for pid in ('cuda-0-40-21', 'mlx-cuda-0-40-21'):
    assert e['profiles'][pid]['mlx_build'].startswith('6a4891e5'), pid
assert e['profiles']['cuda-0-40-21']['llama_cpp_build'] == '59b716523'
assert e['poison']['cuda-0-40-21']['model'] == 'qwen2.5vl:3b-q4_K_M'
print('run-local expectations:', dst, sorted(k for k in e['expect'] if k.endswith('0-40-21')))
