# Monochord Roadmap

Work in strict order: **`QUICKFIXES.md` first**, then **Priorities** top down. Commit each numbered item separately.

## Priorities

*(None currently — awaiting next triage.)*

## Triage bar

Every export in `from monochord import *` costs context tokens in every agent session. A new DSL export must pass all four checks:

1. **Evidence across independent projects:** at least two independent projects hit the gap (one simulated-user run counts as one project).
2. **Not a 5-line recipe:** if it can be written cleanly in 3–5 lines with existing primitives, document it in `monochord/guides/` instead.
3. **Primitive over preset:** add one general synthesis, routing, mapping or timing capability rather than a genre preset or instrument wrapper.
4. **Testable in `check` and `render`:** its units, validation and audio effect can be verified deterministically.

Remove unused or duplicate exports when they no longer pull their weight (warn in `check` for one release if existing scripts depend on them).
