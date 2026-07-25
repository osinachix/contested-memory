"""Pipeline stage: corpus -> extractor -> graph.

CLI: `python -m cm.ingest data/corpus/` (or `--offline` to replay cached
extractor output instead of calling the API).

Reads every .txt file in the given directory, runs the extractor over
each one, resolves each extracted (subject, predicate, object) triple's
subject/object text against a small declared-alias table (exact match
only -- no fuzzy entity resolution), and appends the resulting claims to
a fresh MemoryGraph. The graph is written to data/graph.json after every
document, not only at the end, so the separate cm.verify / cm.query /
cm.conflicts processes can pick up whatever has been ingested so far even
if a later document's API call fails -- a live run costs real money per
document, and losing already-completed work to one bad call would waste
it. A claim the graph rejects (non-verbatim span, duplicate id) is dropped
and logged to stderr, not repaired -- ingestion continues with the rest.
A missing or corrupted --offline cache entry for one document is handled
the same way: skip that document, keep going.
"""

import argparse
import json
import sys
from pathlib import Path

from cm.agents.extractor import ExtractedClaim, extract, load_cached
from cm.agents.extractor import OFFLINE_DIR as EXTRACTOR_CACHE_DIR
from cm.graph import InvalidClaimError, MemoryGraph
from cm.schema import Claim
from cm.store import GRAPH_PATH, load_corpus, save_graph

# Declared aliases: exact-match normalization only, per project scope.
# Empty for this corpus -- every document refers to each company by the
# same canonical name throughout. Populate as real aliasing needs appear.
DECLARED_ALIASES: dict[str, str] = {}


def canonical_label(raw: str) -> str:
    label = raw.strip()
    return DECLARED_ALIASES.get(label, label)


def _to_claim(extracted: ExtractedClaim, doc_id: str) -> Claim:
    return Claim(
        subject_id=canonical_label(extracted.subject),
        predicate=extracted.predicate,
        object=canonical_label(extracted.object),
        source_doc=doc_id,
        source_span=extracted.source_span,
        extracted_by="extractor",
        status="asserted",
    )


def ingest(
    corpus_dir: Path,
    *,
    offline: bool = False,
    graph_path: Path = GRAPH_PATH,
    cache_dir: Path = EXTRACTOR_CACHE_DIR,
) -> MemoryGraph:
    corpus = load_corpus(corpus_dir)
    if not corpus:
        raise RuntimeError(f"no .txt documents found in {corpus_dir}")

    graph = MemoryGraph(corpus)
    entities: set[str] = set()
    total_extracted = 0
    total_appended = 0

    for doc_id, text in corpus.items():
        if offline:
            try:
                extracted = load_cached(doc_id, cache_dir)
            except (FileNotFoundError, json.JSONDecodeError) as exc:
                print(f"[ingest] {exc}; skipping {doc_id}", file=sys.stderr)
                continue
        else:
            extracted = extract(doc_id, text, cache_dir=cache_dir)

        total_extracted += len(extracted)
        kept = 0
        for item in extracted:
            claim = _to_claim(item, doc_id)
            try:
                graph.append(claim)
            except InvalidClaimError as exc:
                print(f"[ingest] dropped claim from {doc_id}: {exc}", file=sys.stderr)
                continue
            entities.add(claim.subject_id)
            entities.add(claim.object)
            kept += 1
            total_appended += 1

        print(f"{doc_id}: {len(extracted)} extracted, {kept} kept")

        # Save after every document, not just at the end: if a later
        # document's live API call fails, everything ingested so far is
        # already on disk rather than lost with the whole run.
        save_graph(graph, graph_path)

    print(
        f"\nIngested {total_appended}/{total_extracted} claims across "
        f"{len(entities)} entities from {len(corpus)} documents -> {graph_path}"
    )
    return graph


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m cm.ingest",
        description="Extract claims from a corpus of documents into the memory graph.",
    )
    parser.add_argument(
        "corpus_dir", type=Path,
        help="directory of .txt documents, e.g. data/corpus/",
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="replay cached extractor output instead of calling the API",
    )
    args = parser.parse_args(argv)

    if not args.corpus_dir.is_dir():
        print(f"error: {args.corpus_dir} is not a directory", file=sys.stderr)
        raise SystemExit(1)

    try:
        ingest(args.corpus_dir, offline=args.offline)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
