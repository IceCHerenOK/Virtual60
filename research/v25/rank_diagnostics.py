"""Historical algorithm excerpt; private artifact loaders and launchers excluded."""
import math
import numpy as np

def best_rank(lo, y, py):
    """Positions if all free mass goes to y. Give both endpoints at ties."""
    assert 0 <= y < lo.size and 0 <= lo[y] <= py
    return (1 + int(np.count_nonzero(lo > py)),
            1 + int(np.count_nonzero(lo >= py)) - int(lo[y] == py))


def copy_rule(pc, h, ids, mask, *, uniform=False):
    """Redistribute 1/8 of ordinary rare excess, with decay and causal context."""
    pos = np.flatnonzero(mask[ids])
    excess = h[mask] - pc[mask]
    assert excess.min() >= 0
    mass = float(excess.sum())
    if not len(pos) or mass == 0:
        return h
    p = h.copy()
    p[mask] -= .125 * excess
    weights = (np.ones(len(pos)) if uniform else
               np.exp2(-(len(ids) - 1 - pos) / 32.))
    np.add.at(p, ids[pos], (.125 * mass / weights.sum()) * weights)
    assert np.isfinite(p).all() and abs(p.sum() - 1.) < 2e-12
    assert (p[mask] >= pc[mask]).all() and np.array_equal(h[~mask], p[~mask])
    return p


def measure(pc, h, ids, y, mask, end):
    # EOS is a competitor. Mass cannot be taken from EOS or reserved IDs.
    p = copy_rule(pc, h, ids, mask)
    control = copy_rule(pc, h, ids, mask, uniform=True)
    lo = h.copy()
    lo[mask] = pc[mask]
    free = float((h[mask] - pc[mask]).sum())
    cases = {"H": (h, h[y]), "all_free_oracle": (lo, pc[y] + free),
             "one_eighth_oracle": (h - .125*(h-lo), h[y] + .125*(free - (h[y]-pc[y]))),
             "prefix_copy": (p, p[y]), "uniform": (control, control[y])}
    out = {}
    for key, (floor, py) in cases.items():
        good, bad = best_rank(floor[:end+1], y, py)
        out[key + "_top40"] = int(good <= 40)
        out[key + "_tie40"] = int(good <= 40 < bad)
        out[key + "_top1"] = int(good == 1)
        out[key + "_top40_new"] = int(good <= 40 and not out["H_top40"])
        out[key + "_top40_lost"] = int(good > 40 and out["H_top40"])
    assert not out["all_free_oracle_top40_lost"] and not out["one_eighth_oracle_top40_lost"]
    out["delta_copy_bpt"] = math.log2(h[y]/p[y])
    out["delta_uniform_bpt"] = math.log2(h[y]/control[y])
    if y not in ids:
        assert p[y] == control[y] and pc[y] <= p[y] <= h[y]
        assert out["delta_copy_bpt"] <= math.log2(8/7)+1.e-12
    out["changed"] = int(h[y] != p[y])
    out["delta_copy_log2_rare_rank"] = math.log2(
        (1+np.count_nonzero(p[mask] > p[y])) / (1+np.count_nonzero(h[mask] > h[y])))
    return out
