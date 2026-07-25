> ⚠️ Work in progress -- core memory policy implemented and tested (44 passing tests); live end-to-end agent run pending.

# Contested Memory

**A provenance-first, append-only graph memory for collaborative LLM agents.**

---

Modern LLM agents increasingly rely on external memory to accumulate information
across documents, tasks and sessions. Existing memory systems are strong on storage
and retrieval, but weaker on the questions that matter once agents begin to *write*
as well as read: where did this claim come from, does it still hold, and does it
conflict with something another agent recorded?

Recent surveys of agent memory and of provenance in LLM agents identify this as an
open problem -- memory items rarely carry source attribution, write time, update
history, conflict status or invalidation events, and most systems resolve a
contradiction by overwriting rather than recording it.[^1][^2]

This is a research prototype exploring one possible answer: an **append-only memory
policy where every claim carries its provenance, and a disagreement between agents
produces a linked competing claim rather than a silent overwrite**.

> **Status: prototype, mechanically complete, not yet exercised against a live model.**
> 30-document corpus, in-memory graph handed between CLI stages via a flat JSON
> snapshot, two agents. Every pipeline stage (ingest, verify, query, conflicts) is
> built and unit-tested, and the orchestration logic -- entity resolution, append-only
> storage, cross-document conflict detection, n-hop traversal -- has been verified
> end-to-end using scripted stand-ins for the two agents. No live API call has yet
> succeeded against this project's account, so actual extraction and verification
> quality on real model output is untested. The [Limitations](#limitations) section is
> the most important part of this document. This implements a design stance that
> others in the field are also exploring; it does not claim a new architecture.

---

## Contents

- [The problem, concretely](#the-problem-concretely)
- [Research question](#research-question)
- [Memory model](#memory-model)
- [Architecture](#architecture)
- [Related work](#related-work)
- [Running it](#running-it)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Open questions](#open-questions)
- [License](#license)

---

## The problem, concretely

Retrieval-augmented generation treats the corpus as read-only: chunk, embed, retrieve
nearest neighbours, generate. That holds up until the system must accumulate
knowledge, at which point three things break.

**Flat retrieval has no notion of a hop.** *"Which suppliers did the company that
acquired Acme also use?"* is two hops through a relation. Nearest-neighbour search
over text chunks cannot express that.

**Writing is unmanaged.** Once agents write, an update policy is required. RAG has no
answer because RAG never writes.

**Conflicts disappear.** Two documents disagree; the retriever returns whichever chunk
embeds closer to the query. The disagreement -- often the most informative thing in the
corpus -- is never surfaced.

A graph-structured store addresses the first. An append-only write policy with
provenance addresses the second and third. That is the whole thesis of this prototype.

---

## Research question

> When multiple agents build a shared memory from overlapping sources and reach
> incompatible conclusions, what update policy preserves the disagreement and its
> provenance without degrading retrieval?

The prototype does not answer this. It makes the question concrete enough to study,
and surfaces the sub-questions listed under [Open questions](#open-questions).

---

## Memory model

Two node types, one claim type. Deliberately minimal.

```python
Entity(id, label, aliases[])

Claim(id, subject_id, predicate, object,
      source_doc, source_span,          # provenance: where it came from
      extracted_by, extracted_at,       # provenance: who wrote it, when
      status,                           # asserted | confirmed | contested | unverifiable
      contests_id)                      # link to the claim this one disputes
```

| `status` | meaning |
|---|---|
| `asserted` | written by the extractor, not yet checked |
| `confirmed` | the verifier found support in the cited span |
| `contested` | the verifier found evidence contradicting it |
| `unverifiable` | the cited span neither supports nor contradicts |

### The update policy

1. **Claims are immutable.** Nothing is edited or deleted, ever.
2. **Every claim carries provenance** -- source document, character span, writing
   agent, timestamp.
3. **A contradiction appends.** The verifier writes a *new* claim with
   `status=contested` and `contests_id` pointing at the disputed claim. Both remain.
4. **Retrieval returns contested claims as contested**, with both sources attached.
   No confidence score, no automatic winner.

The append-only discipline here is borrowed from regulated data capture, where an
amended value must preserve the original alongside who changed it, when, and from what
to what. The same pattern is implemented in the audit trail of my
[PRO-FLOW](https://github.com/osinachix/PRO-FLOW) prototype.

---

## Architecture

```
   documents
       │
       ▼
  ┌─────────────┐
  │  Extractor  │  document → (subject, predicate, object) + source span
  └─────────────┘
       │  asserted claims
       ▼
  ┌─────────────────────────────┐
  │        Memory graph         │  append-only claim log
  └─────────────────────────────┘
       │  ▲                    │
       │  │ confirmed /        │  n-hop traversal
       ▼  │ contested /        ▼
  ┌─────────────┐ unverifiable  ┌─────────────┐
  │  Verifier   │               │    Query    │
  └─────────────┘               └─────────────┘
```

**Extractor** reads one document and emits triples with the exact span each was drawn
from. It is instructed to emit nothing where a relation is not stated -- absence in the
source is a finding, not a gap to fill.

**Verifier** takes each asserted claim, re-reads *only* the cited span plus sibling
claims about the same subject, and rules on it. It never sees the extractor's
reasoning -- it checks the claim against the document, not the extractor's work.

Both agents produce structured output validated against a Pydantic schema. Anything
failing validation is rejected and logged rather than repaired: a malformed claim is a
signal about the prompt, not something to paper over.

---

## Related work

**MemGPT / Letta** treats the LLM as an operating system, paging information between
context and external storage. Influential on the framing of memory as managed state,
but relies on recursive summarisation, which loses the exact source text this prototype
depends on.

**Mem0** implements a tiered memory hierarchy combining vector retrieval, graph storage
and key-value indexing, and established a broad head-to-head comparison of memory
approaches on the LoCoMo benchmark. Its update path reconciles new facts against old
ones; contradictions are resolved rather than retained.

**Zep / Graphiti** brought temporal knowledge graphs into agent memory, distinguishing
"true now" from "true last quarter" -- the strongest existing answer to fact change, and
complementary to this work. Temporal validity handles *supersession*; it does less with
*disagreement between concurrent sources*.

**GraphRAG** builds community structure over a knowledge graph for global sensemaking,
and is the closest comparison for the retrieval half of this prototype. It is a
read-path system; construction is a separate offline step rather than something agents
do incrementally.

**This prototype** takes the minority design stance identified in recent surveys: keep
contradictions live, each with its provenance, and let the agent or a human reason over
them. The contribution is not a new architecture but a small, inspectable
implementation of that policy, plus an articulation of what it leaves unresolved.

---

## Running it

### Prerequisites

- Python 3.11 or later
- `git`
- An [Anthropic API key](https://console.anthropic.com/) -- only needed for the
  live `cm.ingest` / `cm.verify` steps below. Skip it entirely to just read the
  code or run the test suite.

### Setup

```bash
git clone https://github.com/osinachix/contested-memory
cd contested-memory
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and set your key:

```
ANTHROPIC_API_KEY=sk-ant-...
```

Every command below also accepts `--help`.

### Run the tests

No API key needed. 44 tests cover the schema, the append-only graph, pipeline
orchestration, and offline replay -- all against synthetic data, no network
calls:

```bash
pytest tests/ -v
```

```
collecting ... collected 44 items

tests/test_append_only.py::test_contesting_claim_leaves_original_unchanged_and_both_present PASSED [  2%]
tests/test_append_only.py::test_mutating_a_claim_raises PASSED           [  4%]
tests/test_append_only.py::test_no_mutating_methods_besides_append PASSED [  6%]
...
44 passed in 0.8s
```

This is the fastest way to confirm the environment is set up correctly before
spending any API budget.

### Run the pipeline

Ingest the sample corpus, then verify:

```bash
python -m cm.ingest data/corpus/
python -m cm.verify
```

Both make real API calls and cost real (small) amounts of money: `cm.ingest`
makes one call per document, and `cm.verify` can make several per claim (it
compares each claim against every earlier claim about the same subject -- see
[Limitations](#limitations) for why). To try this cheaply first, point
`cm.ingest` at a directory containing just a few `.txt` files instead of the
full `data/corpus/`.

> No live run against this project's account has succeeded yet (see
> [Limitations](#limitations)), so the output blocks below aren't from the
> full 30-document corpus -- that data doesn't exist yet, and this document
> won't guess at numbers it can't back up. They're real output from actually
> running this same code against a genuine 3-document subset of the corpus
> (`doc_01.txt`, `doc_04.txt`, `doc_11.txt` -- the exact contradiction
> described throughout this README), with hand-written stand-in agent
> responses in place of a live API call. The *format* below is exactly what a
> live run produces; only the underlying claims are a stand-in.

`cm.ingest` prints one line per document -- how many claims the extractor
returned, and how many survived the graph's verbatim-span check -- then a
summary:

```
doc_01.txt: 1 extracted, 1 kept
doc_04.txt: 1 extracted, 1 kept
doc_11.txt: 1 extracted, 1 kept

Ingested 3/3 claims across 3 entities from 3 documents -> data/graph.json
```

`cm.verify` prints one line per asserted claim -- its verdict, and which
earlier claim it contested, if any -- then a summary:

```
doc_01.txt: Acme Corp -- confirmed
doc_04.txt: Acme Corp -- confirmed
doc_11.txt: Acme Corp -- contested (contests doc_04.txt)

confirmed: 2  contested: 1  unverifiable: 0  dropped: 0
```

Note that `doc_04.txt`'s original claim stays `asserted` forever -- the
"confirmed" above is a *separate*, newly appended claim recording the
verifier's ruling, per the update policy: nothing is ever edited in place.

Query across two hops:

```bash
python -m cm.query "acquisitions by Acme" --hops 2
```

```
[ASSERTED] Acme Corp --[acquired]--> Bellweather Ltd  (doc_04.txt)
[ASSERTED] Acme Corp --[failed to acquire]--> Bellweather Ltd  (doc_11.txt)
[CONFIRMED] Acme Corp --[acquired]--> Bellweather Ltd  (doc_04.txt)
[CONTESTED] Acme Corp --[failed to acquire]--> Bellweather Ltd  (doc_11.txt)
```

Both the original asserted claims and the verifier's ruling claims show up --
traversal doesn't hide history, it returns everything reachable, tagged with
its own status. (`--hops 2` returns the same four lines here only because
this 3-document subset has nothing for a second hop to reach -- `Bellweather
Ltd` never appears as anyone's subject in it. Against the full corpus,
`doc_02.txt`'s Bellweather Ltd profile would supply that.)

Inspect what the agents disagreed about:

```bash
python -m cm.conflicts
```

```
CONTESTED  Acme Corp --[acquired]--> Bellweather Ltd
  asserted   doc_04.txt §3   "Acme completed its purchase of Bellweather in March"
  contested  doc_11.txt §1   "the Bellweather deal collapsed before completion"
  → both retained; no resolution applied
```

`cm.conflicts` is the one place the noise above disappears: it groups only
the claims linked by `contests_id` and prints just those, with the paragraph
each span came from (`§3`, `§1`) and no score or winner -- matching the update
policy exactly.

### No API key?

Both `cm.ingest` and `cm.verify` support `--offline`, replaying cached agent
responses from `data/offline/` instead of calling the API:

```bash
python -m cm.ingest data/corpus/ --offline
python -m cm.verify --offline
python -m cm.conflicts
```

`cm.query` and `cm.conflicts` never call an agent, so they need no flag
either way. **Note:** this only replays responses a prior *live* run has
already cached. `data/offline/` currently ships empty -- no live run against
this project's account has succeeded yet (see [Limitations](#limitations)) --
so right now `--offline` runs cleanly but skips every document rather than
demonstrating the pipeline. Once a live run succeeds and populates the cache,
this becomes a genuine no-API-key path.

---

## Repository layout

```
contested-memory/
├── cm/
│   ├── schema.py       Pydantic models: Entity, Claim
│   ├── graph.py        in-memory graph, append-only claim log
│   ├── agents/
│   │   ├── extractor.py
│   │   └── verifier.py
│   ├── ingest.py       corpus → extractor → graph
│   ├── verify.py       graph → verifier → graph
│   ├── query.py        n-hop traversal
│   └── conflicts.py    list contested claims with both sources
├── docs/
│   └── design.md       design document: model, policy, open questions
├── data/
│   ├── corpus/         30 short documents, two deliberate contradictions
│   ├── offline/        pre-generated outputs for the no-API-key path (currently empty)
│   └── graph.json      claim snapshot handed between CLI stages (generated, git-ignored)
├── tests/
├── requirements.txt
├── pyproject.toml      pytest configuration only -- no build/packaging metadata
├── .env.example
├── LICENSE
└── README.md
```

---

## Limitations

Named plainly, because at this stage the gaps matter more than the features.

- **Never yet run against a live model.** No API call against this project's account
  has succeeded (a persistent billing block), so extraction and verification have only
  been exercised through unit tests with scripted, deterministic stand-ins for the two
  agents. Whether the extractor actually avoids inference in practice, and whether the
  verifier's rulings are sound, is unverified on real model output. Currently the
  largest gap -- everything below is downstream of it.
- **No quantitative evaluation.** There is no labelled dataset of known-contradictory
  documents here, so precision and recall of conflict detection are unmeasured.
- **`--offline` currently has nothing to replay.** The replay mechanism itself is built
  and unit-tested, but `data/offline/` ships empty as a consequence of the point above,
  so `--offline` runs cleanly but silently skips every document rather than
  demonstrating the pipeline.
- **Entity resolution is exact-match plus a small alias list.** "IBM" and "International
  Business Machines" unify only if declared. Real coreference resolution is out of scope.
- **The `Entity` model is not actually used as stored state.** `subject_id` and `object`
  are canonical label strings resolved through the alias table at ingest time; no
  separate entity registry exists in the graph.
- **No scale story.** Tested on 30 documents, in memory. Nothing here says anything
  about 30,000.
- **`cm.verify` has no relevance pre-filter.** Every asserted claim is compared against
  *every* earlier claim sharing its subject, regardless of topic, deliberately, to avoid
  a cheap heuristic silently missing a real contradiction. The pairwise cost at larger
  corpus sizes is untested.
- **Two agents, not many.** One writer, one checker. Competing extractors, consensus
  protocols and domain-specialised agents are untested.
- **Verifier and extractor share a model family.** Correlated failure modes are likely
  and unmeasured; a cross-model verifier would be the better design.
- **No real persistence.** The graph is handed between CLI invocations as a flat JSON
  snapshot (`data/graph.json`), not stored in a database -- no query engine, indexing,
  or concurrent-write support.
- **Conflict detection is binary.** "Revenue was $4.2m" versus "$4.19m" is treated the
  same as "the deal closed" versus "the deal collapsed."

---

## Open questions

The interesting part. These are what a longer research programme would address.

**A typology of conflict.** Numerical imprecision, temporal supersession, partial
overlap and flat contradiction are different phenomena. A useful system needs to
distinguish them rather than returning a boolean.

**Propagation.** If a claim derived from another later becomes contested, does the
derived claim inherit that status? Naively yes -- but that risks one bad source turning
the whole graph contested.

**Trusted supersession.** Append-only handles disagreement between peers. It handles
less well the case where an authoritative source arrives later and genuinely should
override, without deleting the history.

**Does structure actually help, and where?** Untested. Multi-hop queries should favour
graph traversal; single-fact lookups probably favour flat retrieval. Establishing the
crossover point requires the evaluation this prototype does not have.

**Evaluation design.** Comparing against RAG and GraphRAG baselines on multi-hop
accuracy, provenance recall and contradiction detection is the obvious next step, and
deliberately out of scope here -- a comparison run badly is worse than none.

---

## License

[MIT](LICENSE).

[^1]: *From Agent Traces to Trust: A Survey of Evidence Tracing and Execution Provenance
in LLM Agents* (2026) -- identifies memory provenance as a distinct open problem, and
lists source attribution, write time, update history, conflict status and invalidation
events as metadata future memory systems should carry.

[^2]: *Memory for Autonomous LLM Agents: Mechanisms, Evaluation, and Emerging Frontiers*
(2026) -- surveys the write–manage–read loop and the engineering realities of write-path
filtering and contradiction handling.
