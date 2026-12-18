# Parallel B compression experiments: selected historical source

This archive contains project-authored algorithms from B3.1 through B3.5,
B4.0, and B4.1. It is not a result export, training recipe, or standalone
reproduction bundle. No model weights, original held-out matrices, corpora,
artifact writers, original runner scripts, credentials, or job traces are included.

| Source | Behavior |
| --- | --- |
| b31..b35/stats.py | Historical distinct paired block statistics, controls and thresholds for each experiment. |
| b41/stats.py | Historic B4 vs RVQ paired summaries and combined lower-bound diagnostics. |
| b32/selector.py | For one supplied 1024 x 64 matrix and three same-size packed candidates, decode each via a caller-supplied decoder, score relative squared distortion, and keep the first in the historical B4/RVQ/sign order on exact ties. |
| b33/witness.py | Analytic dyadic layout example: a row permutation mixes local structure without changing base labels. It is not one of the held-out evaluation cases. |
| b40/compact.py and b40/rvq.py | Independent, standard-library wire implementations for one shared 64-element input and 1,024 outputs. Intermediate binary32 rounding is explicit. |
| b40/verify.py and b40/one.py | Independent numerical reference/one-coefficient checks accepting caller arrays, bytes and evaluator functions. Any evaluator isolation or artifact trust is the caller's responsibility. |

The statistics modules use NumPy and expect caller-supplied rows matching
their original per-branch schema; their registered thresholds are study
assumptions, not general acceptance rules. The selector and layout example
also use NumPy; B4.0 implementations use the Python standard library. Use
a dedicated import root to avoid similarly named modules in an older
checkout. This archive is not included in the default smoke suite.

The adapted selector's decoder is deliberately external; it does not fit
candidates, load old paths, dispatch a subprocess or infer from a live
model. It checks returned shape and finite real values. The other staged
Python modules are byte-identical to their source snapshots. A Python
syntax and source-name check is not a historical benchmark or runtime QA.

The earlier V27 package already includes its own integrated B-family
fit/quality/route code, and is not needed to read the selected source here.
No license or authorship claim about third-party dependencies is made.
