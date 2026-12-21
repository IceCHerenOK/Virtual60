"""Check AD17.csv and recompute macro scores using only the standard library."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

with Path(__file__).with_name("AD17.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

groups = defaultdict(dict)
for r in rows:
    run, panel, method = r["run"], r["panel"], r["method"]
    key = run, panel, method
    seed = int(r["seed"])
    assert seed not in groups[key]
    assert int(r["windows"]) == (144 if panel.startswith("tech-") else
                                  43 if panel == "fiction-ru" else 48)
    bpt, hit = float(r["bpt"]), float(r["top1_pct"])
    assert 0 < bpt < 20 and 0 <= hit <= 100
    groups[key][seed] = bpt, hit

methods = ("baseline", "single", "soft", "constant")
panels = [f"{d}-{l}" for d in ("tech", "science", "fiction", "dialogue")
          for l in ("en", "ru")]
expected = {("17.8", p, m) for p in panels for m in methods}
expected.update((r, p, m) for r in ("17.3-KN2", "17.3-KN5", "17.5", "17.6", "17.7")
                for p in panels[:2] for m in ("neural", "KN", "constant", "adaptive"))
assert set(groups) == expected
assert all(set(g) == {42103, 42107, 42113} for g in groups.values())
for p in panels[:2]:
    for seed, pair in groups["17.8", p, "baseline"].items():
        prior = groups["17.6", p, "adaptive"][seed]
        assert abs(prior[0] - pair[0]) < 1e-5 and prior[1] == pair[1]

def score(panel, method):
    return mean(v[1] for v in groups["17.8", panel, method].values())

for p in panels:
    print(p, *(f"{score(p, m):.2f}" for m in methods))
macro = [mean(score(p, m) for p in panels) for m in methods]
assert [round(x, 2) for x in macro] == [25.78, 32.83, 33.16, 29.62]
print("Macro", *methods, *(f"{x:.2f}" for x in macro))
print("Soft vs baseline, percentage points", round(macro[2] - macro[0], 2))
