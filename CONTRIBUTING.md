# Contributing (draft)

This is a local draft prepared under [Apache License 2.0](LICENSE) for project-controlled materials. There is no live submission channel for this draft. If published later, submit only contributions that you have the right to offer under the project's terms; disclose third-party origins and keep required notices intact.

For review of this candidate:

- State the invariant your change should protect and provide a small regression test. Run `python -B -X utf8 -m smoke` from this folder.
- Keep the CPU checks deterministic and offline, with no runtime downloads. Propose dependency, format, or scope changes separately.
- Put only newly authored synthetic fixtures here. Do not copy private traces, model weights, credentials, licensed assets, hidden evaluation inputs, or Git history.
- Explain the provenance of any proposed material. Reference code is not a reproduction of private scores; say exactly what a test does and does not establish.
