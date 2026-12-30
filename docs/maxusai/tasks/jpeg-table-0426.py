"""The paired table of jpeg-0426.sh. usage: jpeg-table-0426.py <suite dir> <model> ..."""
import json
import sys
from math import comb

V, models = sys.argv[1], sys.argv[2:]
bad = 0
print("| model | production | fold | right only on production | right only on the fold | McNemar exact p | answers that differ | token counts that differ | empty answers, production / fold | errors |")
print("|---|---|---|---|---|---|---|---|---|---|")
for m in models:
    s = m.replace(".", "-").replace(":", "-")
    try:
        p, f = (json.load(open(f"{V}/ext_jp0426{a}-{s}_ocrbench.json"))["records"] for a in "pf")
    except OSError as e:
        print(f"| {m} | not measured: {e.filename} |")
        bad = 1
        continue
    if [r["i"] for r in p] != [r["i"] for r in f]:
        sys.exit(f"{m}: the arms do not hold the same rows")
    errors = sum(bool(r.get("error")) for r in p + f)
    if errors:
        print(f"| {m} | not measured: {errors} of {len(p) + len(f)} requests failed |")
        bad = 1
        continue
    ok = lambda r: bool(r.get("ok"))
    lost, won = sum(ok(a) and not ok(b) for a, b in zip(p, f)), sum(ok(b) and not ok(a) for a, b in zip(p, f))
    n = lost + won
    pv = min(1, 2 * sum(comb(n, j) for j in range(min(lost, won) + 1)) / 2**n) if n else 1
    diff = lambda k: sum(a.get(k) != b.get(k) for a, b in zip(p, f))
    empty = [sum(not (r.get("pred") or "").strip() for r in x) for x in (p, f)]
    print(f"| {m} | {sum(map(ok, p))} of {len(p)} | {sum(map(ok, f))} of {len(f)} | {lost} | {won} | {pv:.3f} | {diff('pred')} | {diff('prompt_eval_count')} | {empty[0]} / {empty[1]} | 0 |")
sys.exit(bad)
