# Design

This document describes the system as it was built and what actually happened
when it was run: the data model, the update policy that governs how the graph
changes, the retrieval policy that governs how it's read, and the open questions
the build and its runs surfaced. It assumes the README's framing (the research
question, the related work) and goes one level deeper -- into the actual code in
`cm/`, the design tensions that came up while writing it, and the concrete results
of actually exercising it. Where this document and the README's
[Limitations](../README.md#limitations) section overlap, this one explains *why*
each limitation exists as a consequence of a specific decision, rather than just
naming it.

Every claim below is grounded in code that exists and is tested -- `pytest` currently
covers 44 tests across schema, graph, ingest, verify, query, conflicts, and the
verifier's pure-logic pieces. What is *not* yet true, stated plainly up front: no
live API call has succeeded against this project's account, so the two agents'
actual prompts have never produced real output. Everything about orchestration --
how claims move through the pipeline, how conflicts get detected and recorded, how
retrieval walks the graph -- has been exercised end-to-end with scripted,
deterministic stand-ins for the extractor and verifier. That distinction matters
enough that it reappears throughout this document rather than being confined to a
disclaimer.

---

## Model

Two Pydantic v2 models live in `cm/schema.py`: `Entity` and `Claim`. `Entity` holds
`id`, `label`, and a declared `aliases` list. `Claim` holds `id`, `subject_id`,
`predicate`, `object`, the provenance quartet (`source_doc`, `source_span`,
`extracted_by`, `extracted_at`), `status`, and `contests_id`. Both models set
`extra="forbid"`, so a stray or misspelled field from agent output fails
validation instead of being silently dropped. `status` and `extracted_by` are
`Literal` types (`asserted | confirmed | contested | unverifiable`, and
`extractor | verifier` respectively) specifically so a typo in either is a
validation error, not a new silent state. String fields that matter for provenance
(`subject_id`, `predicate`, `object`, `source_doc`, `source_span`) carry
`min_length=1`, catching empty-string claims before they can enter the graph.

`Claim` is frozen (`model_config = ConfigDict(frozen=True)`). Once constructed, no
field can be reassigned -- Pydantic raises `ValidationError` on the attempt. This is
the schema-level half of the append-only guarantee; the other half lives in
`MemoryGraph`.

**The subject_id / Entity gap.** The schema names a field `subject_id`, which reads
as a foreign key into a stored `Entity` table. That table doesn't exist at
runtime. `Entity` is defined and tested in isolation, but nothing in the running
pipeline ever constructs or stores one. Instead, `cm/ingest.py` resolves each
extracted `subject`/`object` string through `canonical_label()` -- a `.strip()`
plus a lookup against a small, hand-declared `DECLARED_ALIASES` dict -- and uses
that normalized *string* directly as `subject_id`. Two claims about "Acme Corp"
are the same subject only because the text happens to match exactly (or an alias
was declared connecting two different spellings); there is no separate identity
independent of the label. This was a deliberate simplification, not an oversight:
building a real entity registry would have meant giving `MemoryGraph` a second
piece of mutable state to manage (create-entity-if-missing is itself a mutation),
which sits uncomfortably against the invariant described below -- "exactly one
mutating method." Treating the label as the identity keeps that invariant
literally true, at the cost of the entity resolution the schema's shape implies.
It's listed as its own item in Limitations because the cost is real: two
documents that name the same company slightly differently become two disconnected
subjects with no shared history, silently, rather than a detected conflict.

**MemoryGraph** (`cm/graph.py`) is constructed once with a corpus -- a
`dict[doc_id, text]` -- fixed for the graph's lifetime. Internally it holds a
single `dict[str, Claim]` keyed by claim id. Because Python dicts preserve
insertion order, this one structure serves two purposes at once: O(1) lookup by
id (needed for `contests_id` checks and for `conflicts.py`'s grouping) and the
ordered append log itself, with no second list to keep in sync.

`append(claim) -> str` is the graph's only public mutating method, and it does
more than write to the dict. Before writing, it checks, in order: (1) the claim's
`id` is not already a key -- without this check, constructing a new `Claim` object
with the same `id` as an existing one and calling `append()` again would silently
overwrite history, which is exactly the `update()`-in-disguise the append-only
invariant is meant to rule out; (2) `claim.source_doc` is a key in the corpus
passed at construction; (3) `claim.source_span` is a literal, unnormalized
substring of that document's text -- no `.strip()`, no case-folding, no whitespace
collapsing, because "verbatim" is meant literally and any normalization would let
a near-match through; (4) if `contests_id` is set, it already exists as a key in
the graph, so a contesting claim can never point at nothing. Any failure raises
`InvalidClaimError`, caught by the caller (`cm/ingest.py`, `cm/verify.py`), logged
to stderr, and the claim is dropped -- never retried, never repaired. Read access
(`__iter__`, `__len__`, `__contains__`, `get()`) never exposes the underlying dict,
so nothing outside `append()` can reorder or remove an entry.

---

## Update policy

The update policy is a direct consequence of the model: claims are frozen and the
graph has one write path, so the *only* way to represent "this claim's status
changed" is to append a new, separate claim -- the original is never touched.
Concretely, this happens in two pipeline stages.

**`cm/ingest.py`** -- extractor → asserted claims. For each document, it calls
`cm.agents.extractor.extract()` (or, under `--offline`, `load_cached()`, which
replays a previously-cached raw response through the identical validation path
rather than skipping it). Each returned `ExtractedClaim` -- a lighter shape than
`Claim`, holding just `subject`/`predicate`/`object`/`source_span`, since the
extractor doesn't resolve identity or attach provenance -- is turned into a full
`Claim` with `status="asserted"`, `extracted_by="extractor"`, and handed to
`graph.append()`. A claim `append()` rejects is logged and dropped; ingestion
continues with the rest of the corpus. This is invariant #5 ("malformed output is
rejected, not repaired") enforced twice over -- once by Pydantic at construction,
once by the graph at append time, independent of whether the data came from a
live call or a replayed cache.

**`cm/verify.py`** -- verifier → ruling claims. This is where most of the design
tension in the build showed up. `verifier.verify(claim)` judges a claim against
nothing but its own cited span -- it has no way to know a second document exists,
so on its own it cannot produce a cross-document contradiction. To make the
doc_04/doc_11 style disagreement detectable at all, `cm/verify.py` first checks
each asserted claim against every *earlier* claim (in the order claims were
originally appended -- i.e., document order) that shares its `subject_id`, using
`verifier.compare(claim, sibling)`, which shows the verifier both claims' own
triples and spans and asks it to rule confirmed / contested / unverifiable between
them. The first sibling that yields "contested" wins and the search stops; if none
do, the claim falls back to the narrow `verify()`.

The word *earlier* is load-bearing. Both `doc_04.txt`'s claim (the deal completed)
and `doc_11.txt`'s claim (the deal collapsed) enter the graph as ordinary asserted
claims at ingest time, in document order. If sibling comparison looked in both
directions, which claim ends up "the undisturbed asserted one" and which ends up
"contested" would depend on which one `cm/verify.py`'s internal loop happened to
reach first -- an artifact of iteration, not of anything about the documents. By
restricting comparison to strictly earlier claims, the outcome instead depends
only on which document was ingested first: `doc_04` is never eligible to contest
anything that came before it found nothing, gets confirmed on its own merits, and
by the time `doc_11` is processed, `doc_04`'s claim already exists as an eligible
earlier sibling to compare against. This is deterministic and reproducible, and it
happens to line up with an intuitive reading -- new information disputing old -- but
it is worth being honest that "earlier" and "more trustworthy" are not the same
thing (see Open Questions).

Whatever the final ruling, `cm/verify.py` appends a new claim recording it --
confirmed and unverifiable included, not only contested. The alternative
(recording only contested rulings, leaving the far more common confirmed/
unverifiable outcomes as ephemeral CLI output) would mean the graph could never
answer "was this claim ever checked?" for the ordinary case, which seemed like the
wrong trade given how central provenance is to the whole project. The new claim
carries the *original* claim's `subject_id`/`predicate`/`object`/`source_doc`;
its `source_span` is either the original's own span (confirmed/unverifiable --
there is nothing new to cite) or the verifier's own quoted text (contested).
`contests_id` is set only on a contested ruling, and always points at the
specific earlier claim that was disagreed with -- never at some more recently
appended copy of it -- so the original, first-ingested assertion stays discoverable
and untouched, exactly as invariant #1 requires: "both remain in the log, in
order, forever."

A contested ruling's quoted `source_span` is itself re-validated, not trusted at
face value: `verifier.compare()` requires it to be a verbatim substring of the
*new* claim's own cited span specifically -- never the sibling's -- so a
contesting claim's provenance always traces back to a document it was actually
drawn from. `InvalidRulingError` covers a missing tool call, a Pydantic validation
failure (including a `model_validator` that a contested ruling must carry a
`source_span` at all), or exactly this verbatim check failing. `cm/verify.py`
catches it per comparison or per claim, logs to stderr, and moves on -- the same
reject-don't-repair posture as ingestion.

That posture deliberately does not extend to the API call itself. `InvalidRulingError`
and `InvalidClaimError` cover the model producing output that fails validation --
a signal about the prompt, meant to be seen, not swallowed. A transient network
error or rate limit mid-request is a different kind of failure with nothing to
learn from, and losing already-completed, already-paid-for work to one blip in
a 30-call run would be a real cost, not just an inconvenience. So both
`cm/ingest.py` and `cm/verify.py` call `save_graph()` after every document or
claim, not only once at the end of the run -- a live API error on document 25
still leaves documents 1 through 24 on disk. `save_graph()` itself writes to a
temporary file and renames it into place, so a process killed mid-write can't
leave `data/graph.json` holding truncated JSON either. Neither change touches
what counts as a *valid* claim or ruling -- only how much finished work survives
an interruption. The same reasoning extends to `--offline` replay: a cache file
that exists but isn't valid JSON (`json.JSONDecodeError`) is treated the same as
one that doesn't exist at all -- skip that item, log it, keep going -- rather than
crashing the run over a single corrupted file.

None of those three gaps were caught by the test suite that already existed when
they shipped -- every test up to that point ran the happy path against synthetic
stand-ins, which never fail transiently and are never corrupted, so nothing forced
the failure paths to run. They surfaced from a deliberate audit afterward, rereading
each module against "what does an unreliable network, or a process killed mid-write,
actually do here." Each fix shipped with a regression test reproducing the original
failure -- a live call monkeypatched to raise mid-run, a deliberately malformed
cache file -- so the gap cannot silently reopen. `pytest` grew from 34 tests to 44
over that one pass.

The append-only store, the JSON hand-off between CLI stages, and all four
pipeline stages are also exercised by a full CLI-level rehearsal: genuine corpus
text (`doc_01.txt`, `doc_04.txt`, `doc_11.txt`, copied unmodified), a temporary
cache directory of hand-authored stand-in responses in place of live API output,
and the actual `ingest()`, `run_verification()`, and `find_conflicts()` functions,
called exactly as `cm.ingest` and `cm.verify`'s own `main()` call them. It
reproduced the README's worked example precisely: `doc_04`'s claim stayed
`asserted`, a new `confirmed` claim appeared beside it, and `doc_11`'s came back
`contested` with `contests_id` pointing at `doc_04`'s original. It also confirmed
that the offline path makes no network call under any reachable code path. What
this rehearsal cannot show, because every response it replayed was written by
hand rather than by Claude, is anything about the real prompts: whether the
extractor's discipline against inferring unstated relations and the verifier's
judgment on real language hold up in practice. That is designed for, covered by
44 passing tests at the orchestration level, and not yet validated end to end --
the immediate next step once a live run is possible, not a gap in what has been
built.

Reading the graph has one more honesty check worth naming: `cm/verify.py`,
`cm/query.py`, and `cm/conflicts.py` all warn to stderr, distinctly from their
normal output, when the graph they loaded is empty. Without that, "no contested
claims", "no matching entity found", and an all-zero verification summary are
indistinguishable from "nothing has been ingested yet" -- a missing `cm.ingest`
step and a genuinely quiet corpus would otherwise look identical.

---

## Retrieval policy

Two commands read the graph: `cm/query.py` (n-hop traversal) and
`cm/conflicts.py` (contested-claim listing). Both load a `MemoryGraph` from
`data/graph.json` via `cm/store.py` -- the mechanism that exists purely because
`cm.ingest`, `cm.verify`, `cm.query`, and `cm.conflicts` run as four separate
processes, per the documented CLI, while `MemoryGraph` is deliberately
in-memory-only. `save_graph()` serializes every claim, in append order, via
Pydantic's `model_dump(mode="json")`; `load_graph()` reconstructs a graph by
re-running `graph.append()` for each record in that same order, so every
append-time check -- verbatim span, no duplicate id, `contests_id` integrity --
re-executes on load, not only on the original write. It is flat serialization for
command-to-command hand-off, explicitly not a query engine, not indexed, and not
built for concurrent writers; two processes racing to write it would clobber each
other.

**`cm/query.py`** implements retrieval as traversal, not search, per the
project's scope -- no embeddings, no vector store. A query string is matched
against known entity labels (every claim's `subject_id`, plus any `object` value
that also happens to appear as a `subject_id` elsewhere -- a cheap way to
distinguish "this object looks like an entity" from "this object is a literal
value" without a schema flag for it) using plain, case-insensitive word overlap
after a small stopword list is stripped. The label with the most overlapping
words becomes the seed entity, breaking ties by sorting the candidate labels
first -- without that, a genuine tie would be decided by Python's per-process
string hash randomization, silently picking a different "winner" on different
runs of the same query. Whatever query words are left over become a crude
keyword filter -- a shared four-character-prefix match against predicate words --
applied only to the *first* hop. Later hops traverse outward from whatever
entities the first hop reached, unfiltered. The asymmetry is deliberate: the
query's words describe what relation to start from, but there's no principled way
to derive what a *second*, unstated relation should look like from one free-text
string, so later hops fan out rather than staying pinned to the original keyword.
Concretely, against the real corpus, `"acquisitions by Acme" --hops 2` seeds on
"Acme Corp" (word overlap on "acme"), filters hop one to predicates sharing a
stem with "acquisitions" (catching "acquired"), and lets hop two follow the
resulting object ("Bellweather Ltd") into whatever claims exist about Bellweather,
filter-free.

**`cm/conflicts.py`** is not a search at all -- a direct structural query over
`contests_id`. Every claim with a non-null `contests_id` is grouped with the
specific claim it points at; the group's header is labeled using the *target*
claim's `(subject_id, predicate, object)`, and every claim in the group -- target
plus every claim contesting it -- is printed with its own status, source document,
a computed paragraph locator (the cached document text is split on blank lines;
whichever paragraph contains the cited span verbatim is reported as `§N`), and the
span itself. No score, no winner, matching the project's explicit scope exclusion
of confidence scores.

Both read paths depend on the corpus directory still holding the same document
text the graph was built from -- span re-validation on load and the paragraph
locator both need it. There is no independent index of "what a document said"
apart from the raw `.txt` files plus the claim log itself.

---

## Open questions

These are grounded in specific design tensions the build ran into, not restated
abstractly.

**Directionality stands in for trust, and isn't the same thing.** "Earlier wins
the undisturbed slot" is a processing-order heuristic, used because the system has
no actual notion of source authority to reason with. In the corpus's own planted
scenario, `doc_11` (the correction -- the deal actually collapsed) is the more
accurate report, yet it's the one that ends up labeled "contested" against the
undisturbed "asserted" `doc_04`. Both are faithfully retained, which is the
project's stated goal, but the display reads backward to a human skimming it. A
real trusted-supersession mechanism would need some signal of source authority
that doesn't exist anywhere in this schema.

**Verification cost is unresolved, on purpose.** `cm/verify.py` compares every
asserted claim against *every* earlier same-subject claim, with no relevance
pre-filter. That was a considered choice, not an oversight: pre-filtering by
matching predicate would likely miss the numeric contradiction (same predicate,
different object -- a revenue figure), and pre-filtering by matching object would
likely miss the flat contradiction (same object, differently-worded predicate --
"acquired" versus whatever the extractor produces for "the deal collapsed").
Keeping the comparison exhaustive was the only way to be confident neither planted
contradiction could be silently missed by a cost-saving shortcut. What that
purchases is unmeasured pairwise cost that grows with same-subject claim density --
fine at 30 documents and roughly nine entities, unknown at any larger scale.

**Contested status doesn't propagate.** If claim B contests claim A, and a third
claim C is later compared against A specifically, C's sibling search finds A and
compares directly against it -- with no awareness that A is already disputed. There
is no mechanism that says "factor in that this claim is already contested" when
judging a new one against it. The README names this as an open question in the
abstract; the concrete answer, as built, is that it simply doesn't happen.

**Entity identity is one exact-match string away from silent fragmentation.**
Because `subject_id` is the extracted label itself rather than a resolved
identity, two documents referring to the same real-world entity with even a
slightly different phrasing become two disconnected subjects with no shared claim
history -- not a detected disagreement, just two islands in the graph that never
learn about each other. This is a quieter failure mode than a missed
contradiction, and arguably a more likely one at any corpus larger than this
project's declared-alias list can keep up with by hand.

**Query matching has no precision or recall data.** Word-overlap seed matching
and four-character-prefix predicate filtering are simple enough to fail in both
directions -- two differently-named entities sharing one common word would be
ambiguous, and a predicate phrased in a genuinely different register than the
query's wording could be missed depending on where the shared prefix happens to
fall. No evaluation of this exists, deliberately out of scope per the project's
own stated boundaries around benchmarking.

**Everything above describes orchestration logic, not agent behavior, and that gap
is the largest open question of all.** The append-only store, the JSON hand-off
between CLI stages, and all four pipeline stages are covered by 44 passing tests
that exercise the full orchestration logic with the extractor and verifier
stubbed out: directional comparison, append-per-ruling, offline replay, traversal,
and grouping have all been exercised this way. The agent prompts themselves are a
different matter. Whether the extractor prompt holds the line against inferring
relations that aren't stated, and whether the verifier prompt produces sound
judgments on real, messy language rather than the clean synthetic spans used in
testing, has been designed for but not yet validated against a live run. That
validation is the immediate next step, not a failure of anything built so far --
it is the one piece of this project that requires calling the actual API rather
than reasoning about the code.
