# Offline cognition prototypes

Run from the root of this candidate distribution with Python 3.10 or later.
Only the standard library and local CPU are needed. No model, network, GPU,
account or external tool is used. There is no installation step.

~~~text
python -B -X utf8 -m cognitive
python -B -X utf8 -m unittest -v cognitive.test_demo
~~~

The first command runs four small, freshly authored examples:

- **Learn, restart, and refuse (V30.6).** Infer a formula for a public
  synthetic ternary function. Fresh interpreter processes read the stored
  procedure and query an unmeasured input. A deliberately different toy
  observation revokes the conditional prediction without deleting earlier
  observations. An unrelated unmeasured point then returns an explicit refusal.
- **Compose a learned skill (V31-A).** Learn two leaf functions by scalar
  probes, compose a third within a bounded catalogue, save the proof DAG and
  reload it. Revoking one leaf also blocks dependent skills; old facts remain.
- **Workshop.** Infer nine opaque rules for one integer Box, find a bounded
  path and check it in an in-process toy simulator. A saved path transfers to
  a translated problem, not an arbitrary new shape. A different declared
  revision is refused before a simulator call. No CAD or machinery is used.
- **Evidence (V32).** Rank original Russian excerpts with word/character
  BM25 and use a separate typed parser and symbolic state interpreter. A
  historical value and a revoked current value remain distinct. This is not
  natural-language model inference or a memory benchmark.

For the manual ternary example, choose an unused local label:

~~~text
python -B -X utf8 -m cognitive.v306 learn trial1 demo --budget 9
python -B -X utf8 -m cognitive.v306 predict trial1 2 2 2
python -B -X utf8 -m cognitive.v306 verify trial1 demo-fault 2 2 2
python -B -X utf8 -m cognitive.v306 predict trial1 2 2 1
python -B -X utf8 -m cognitive.v306 memory trial1
~~~

The manual CLI keeps its binary artifacts in its dedicated package-relative
scratch folder; the smoke path removes only its disposable state. The file
checksum is an integrity check, not proof of authenticity or rollback protection.
Prediction based on a unique candidate is still conditional on the supplied
finite grammar; only observations are facts for the example's recorded source.

These examples exercise mechanisms, not original closed test sets or archived
reports. Their counts are counts for these public examples, not evidence about
historical benchmark accuracy, competitive speed, real-world transfer, model
training, language understanding, or equivalence to general-purpose AI. The
private model runtimes, weights, evaluation data and orchestration are excluded.
