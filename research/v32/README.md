# V32: symbolic evidence resolution and grading methods

The source-only modules preserve a canonical source bank, scope-aware
historical state interpretation, a separate symbolic baseline, an
evaluator-side grader, and two later typed/lexical comparison stages.
There are no historical example histories, training/test questions,
prompts, labels, recorded model responses or model-run scripts here.

Import under research.v32 from the distribution root. The code consumes
caller-provided typed synthetic records. Later lexical methods share a
small logistics vocabulary; those public definitions are not answers,
user data, or prompts. Graders accept predictions and an explicit
evaluator-only truth mapping. They do not retrieve, infer or expose gold
data automatically. The field-label classifier is not a general language
understanding claim.

The original language experiments used separately pinned environments,
models, hashes and decoding budgets. Their runtime and test data are not
included. No local or hosted model can be launched by these sources;
historical model results cannot be reproduced from this addendum alone.
