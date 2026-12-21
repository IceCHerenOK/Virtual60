"""Check released panel totals and rounded percentages without private inputs."""
import csv
from pathlib import Path

with Path(__file__).with_name("AD18.csv").open(encoding="utf8") as f:
    rows = list(csv.DictReader(f))

models = {"v61": 46, "v7": 48, "control": 42, "v8": 41, "Qwen": 143}
panels = {"RACE": 128, "DuoRC.ParaphraseRC": 25, "TextbookQA": 122, "DROP": 128, "total": 403}
assert len(rows) == len(models) * len(panels)
for name, exact in models.items():
    group = {r["panel"]: r for r in rows if r["model"] == name}
    assert group.keys() == panels.keys()
    for panel, row in group.items():
        n = panels[panel]
        hits = int(row["exact"])
        assert int(row["n"]) == n and 0 <= hits <= n
        assert 0 <= int(row["unknown"]) <= n - hits
        assert abs(100 * hits / n - float(row["em_pct"])) <= 0.005001
        assert 0 <= float(row["token_f1_pct"]) <= 100
    total = group.pop("total")
    assert int(total["exact"]) == exact
    for key in ("n", "exact", "unknown"):
        assert sum(int(x[key]) for x in group.values()) == int(total[key])
print("AD18 aggregate checks passed")
