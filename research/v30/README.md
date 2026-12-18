# V30: evidence, planning, and revision-bound reuse

This source-only addendum preserves the earlier project implementations,
independent of the public demo. Import from the distribution root as
research.v30.<version>.<module>, for example
research.v30.v302.identify. Python 3.11+ and the standard library suffice
for these components; no interpreter or data migration runs on import.

- v30: manifest grammar and hash, bounded synthetic tool adapter,
  inductive affine learner, evidence snapshots, and goal inversion.
- v301: path constraints, per-tool acquisition and memory banks,
  composition search, and replay checks.
- v302: fixed witnesses, complete finite hypothesis filtering,
  memory-dependent ranking, and checked persistence.
- v303: independently pinned relation contracts, shared-law transfer,
  third-query audit, a separate law store, and accounting helpers.
- v304: a finite law catalogue, adaptive/strong fixed/random controls,
  provenance-bound evidence, and synthetic witness counters.

The tools here are caller-constructed mathematical and geometric simulators,
not remote tools or arbitrary software. Fixed witnesses and complete grammar
constraints are mathematical assumptions, not measured broad generalization.
A supplied SHA pins bytes against a trusted expected value; it does not
authenticate a source, detect implementation drift, or make local Python
an isolation boundary.

This is not the original end-to-end laboratory. Historical runner scripts,
inputs, outputs, process configuration, source journals, and sealed test
artifacts are absent. Do not claim prior benchmark reproduction by importing
the modules. Consumers must provide their own authorized synthetic parameters,
registry pins, and scratch paths.
