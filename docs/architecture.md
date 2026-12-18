# Runtime and release boundary

The source-checkout demo command runs several **independent** reference examples. It does not wire them into a general model or a live tool operator.

~~~mermaid
flowchart LR
    Rows["Explicit typed receipts"] --> Memory["Scoped memory resolver"]
    Memory --> Readout["Known value or explicit unknown + evidence IDs"]
    Factors["Invented arithmetic inputs"] --> Math["Compact entry evaluation and toy controls"]
    Math --> Results["Exact example values and scoped limitations"]
    Replies["Synthetic counted replies"] --> Learner["Finite inference and procedure store"]
    Learner --> Plans["Conditional proposals or refusal"]
    Plans --> Audit["Separate toy audit: retain facts, revoke a bad proposal"]
~~~

Text alternative: typed receipts feed the scoped resolver; invented arithmetic feeds the compact representation examples; synthetic replies feed bounded inference that can later be checked against a toy oracle. The three lanes do not share hidden data.

| Lane | State | Boundary |
|---|---|---|
| Typed memory | Typed event history and checksummed snapshots | Values asserted by the caller are not authenticated facts; an empty scope does not borrow from another scope. |
| Compression reference | Invented toy factors and exact arithmetic | Address count is not independent parameter count; synthetic residual results are not a model score. |
| Cognitive reference | Finite candidate rules, recorded observations and bounded plans | The examples validate only their explicit grammars and toy geometry; unchecked answers remain conditional. |

## Staged provenance

- `typed_memory/` and its examples are a standalone reference implementation, not a port or reproduction of private language-evaluation runs.
- `compression/` contains standalone analytical arithmetic and a summary of earlier results. It does not ship a model, trained codec, or historical notebook.
- `cognitive/` contains a curated subset of deterministic project modules and freshly authored synthetic examples. Dependency imports are scoped to the released tree. Earlier experiment artifacts and hidden evaluation inputs are not included.
- The checkout command uses only the Python standard library. The optional package-build metadata references setuptools, and the draft CI references GitHub's checkout/setup actions; none of those dependencies are vendored.
- This staging tree grants no license. External replication, hosted CI and a third-party rights review have not been performed.
