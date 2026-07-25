# Agent Instructions -- Contested Memory

## What this project is

A research prototype exploring an **append-only, provenance-first memory policy** for
collaborative LLM agents. Two agents build a shared knowledge graph from a document
corpus: an extractor writes claims, a verifier checks them. When the verifier disagrees,
the disagreement is **recorded, not resolved**.

The point of the project is the *policy*, not the plumbing. Every design decision below
exists to protect that policy. If a change would make the code more conventional but
weaken the policy, the policy wins.

This is a prototype for a PhD application. Small, honest and working beats large and
half-finished. Depth over breadth.

---

## The invariants -- do not violate these

These are the project. Breaking one silently makes the whole thing pointless.

### 1. The graph is append-only

`MemoryGraph` has **exactly one mutating method**: `append(claim) -> str`.

There is no `update()`, no `delete()`, no `set_status()`, no method that indexes into
the claim list and reassigns. Do not add one. Do not add one "temporarily". Do not add
one because a caller would be simpler with it.

If something needs to change a claim, it appends a **new** claim with `contests_id`
pointing at the old one. Both remain in the log, in order, forever.

If you find yourself wanting mutation to make a task work, stop and ask me. That
tension is a design question, not an implementation detail.

### 2. Every claim carries provenance

No claim enters the graph without `source_doc`, `source_span`, `extracted_by` and
`extracted_at`. A claim with a missing or invented span is rejected, not repaired.
`source_span` must be text that actually appears in the cited document -- if you can't
locate it verbatim, the claim is invalid.

### 3. The extractor does not infer

The extractor emits a claim **only** where the source states the relation. It does not
combine sentences, does not resolve implications, does not fill plausible gaps.

Absence in the source is a finding, not a blank to be filled.

This is the single most likely thing to go wrong. The default behaviour of a model
asked to extract triples is to produce complete-looking output by inferring. Prompt
against it explicitly, and when testing, check for claims that read as reasonable but
are not stated anywhere.

### 4. The verifier judges the claim, not the extractor

The verifier sees the claim and the cited span. It never sees the extractor's reasoning
or its other outputs for that document. It rules `confirmed`, `contested` or
`unverifiable` against the source text alone.

`unverifiable` is a real answer and must not be treated as a failure case. A span that
neither supports nor contradicts is information.

### 5. Malformed output is rejected, not repaired

Both agents return structured output validated against the Pydantic schema. If
validation fails, log it and drop the claim. Do not retry with a "fix it" prompt, do not
coerce types, do not patch missing fields with defaults.

A malformed claim is a signal about the prompt. Silently repairing it hides the signal.

### 6. Secrets stay in `.env`

Read the API key from `.env` via `python-dotenv`. Never inline a key, never print one,
never commit one. `.gitignore` must exclude `.env` and `.venv/` before the first commit.

---

## Build order -- stop between stages

Build one stage, then stop so I can run it and read the code. Do not scaffold ahead.

1. **`cm/schema.py`** -- `Entity` and `Claim` Pydantic models. Nothing else.
2. **`cm/graph.py`** + **`tests/test_append_only.py`** -- the store and the test that
   proves appending a contesting claim leaves the original untouched. This test is the
   project's central evidence; write it properly.
3. **`cm/agents/extractor.py`** -- document → asserted claims. Test on two or three
   documents only.
4. **`cm/agents/verifier.py`** -- asserted claim → ruling.
5. **`cm/ingest.py`** and **`cm/verify.py`** -- the pipelines that wire agents to the graph.
6. **`cm/query.py`** -- n-hop traversal.
7. **`cm/conflicts.py`** -- list contested claims with both sources.
8. **`--offline` mode** -- replay pre-generated outputs from `data/offline/` so the
   pipeline runs without an API key.

Stage 2 is the one that matters most. Do not rush past it to get to the agents.

---

## Cost and pace

API calls cost money and this is a personal project on a deadline.

- Iterate on **three or four documents**, never the full corpus. Only run all ~30 once
  the pipeline is stable.
- Ask before any run that would process the full corpus or re-extract everything.
- Cache agent outputs to `data/offline/` as you go -- that both saves money and builds
  the offline-mode fixtures for free.
- Prefer a smaller/faster model while iterating on prompts; switch up only when
  measuring quality.

---

## When to ask vs. act

**Act:** writing a stage I've asked for, reading files, fixing a failing test, running
the test suite, writing to `data/offline/`.

**Ask first:** anything that would add a mutating method to the graph, any change to the
schema after stage 2, any full-corpus run, installing a new dependency, adding a
persistence layer or vector store, adding a third agent.

When ambiguous, ask. One question is cheaper than a wrong direction.

---

## Scope -- what NOT to build

Named explicitly because each of these is tempting and none belongs in the prototype:

- **No Neo4j or any database.** In-memory graph only.
- **No vector store or embeddings.** Retrieval is graph traversal. That is the point.
- **No planner or curator agent.** Two agents.
- **No benchmark, no RAG/GraphRAG baseline.** These are future work in the README and
  must stay there. A comparison run badly is worse than none.
- **No web UI.** CLI only.
- **No entity resolution beyond exact match plus a declared alias list.**
- **No confidence scores on claims.** Contested means contested; the caller decides.

If a stage seems to need one of these, that is a finding for the limitations section,
not a reason to build it.

---

## Code standards

- Python 3.11+. Type hints on public functions.
- Pydantic v2 for the schema. `Literal` types for enumerated fields so validation catches
  typos.
- One module, one job. Keep each testable in isolation.
- Docstring at the top of each module: what it does, what it takes, what it returns.
- Prompts live in the agent modules as named constants, not inline in function bodies --
  they will be iterated on and need to be findable.
- `pytest` for tests. Every stage that can be tested without an API call, should be.
- Non-zero exit and a clear stderr message on failure.

---

## Documentation

`README.md` is the public face and already exists -- keep it accurate. If a command in
it stops working or a feature is cut, update the README in the same commit. Every
command in the README must run.

`docs/design.md` comes at the end, not the start: model, update policy, retrieval
policy, open questions. Four to six pages. Do not write it before the code exists;
it should describe what was built, not what was planned.

Limitations are first-class content. When a stage reveals a gap, add it to the README's
limitations list rather than hiding it.

---

## Bottom line

Protect the append-only invariant, make the agents honest about what the sources
actually say, and keep the scope small enough to finish. A working prototype with
named gaps is the goal -- not a complete system.
