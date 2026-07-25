"""Pipeline stage: n-hop traversal over the memory graph.

CLI: `python -m cm.query "acquisitions by Acme" --hops 2`

Retrieval is graph traversal, not search -- no embeddings, no vector
store. Matches the query's words against known entity labels (every
claim's subject_id, plus any object value that also appears as a
subject_id elsewhere in the graph) using plain case-insensitive word
overlap to find a seed entity. The remaining query words become a crude
keyword filter on predicates for the first hop only; later hops traverse
outward from whatever entities the first hop reached, unfiltered, so the
traversal can fan out through the graph rather than staying pinned to the
original keyword.

Prints every claim found, including contested ones, exactly as recorded
-- this command does not resolve or hide disagreement, only conflicts.py
formats it specially. Warns to stderr, distinctly from "no matching
entity found", when the graph itself is empty -- nothing has been
ingested yet is a different situation from a query that legitimately
matches nothing.
"""

import argparse
import sys
from pathlib import Path

from cm.schema import Claim
from cm.store import DEFAULT_CORPUS_DIR, GRAPH_PATH, load_corpus, load_graph

STOPWORDS = {"a", "an", "and", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with"}


def _tokenize(text: str) -> set[str]:
    words = "".join(ch if ch.isalnum() else " " for ch in text.lower()).split()
    return {w for w in words if w not in STOPWORDS}


def _entity_labels(claims: list[Claim]) -> set[str]:
    subjects = {c.subject_id for c in claims}
    objects = {c.object for c in claims if c.object in subjects}
    return subjects | objects


def _find_seed(query_tokens: set[str], labels: set[str]) -> tuple[str | None, set[str]]:
    # Sorted so a tie in overlap size breaks the same way on every run --
    # `labels` is built from set operations, and Python's per-process hash
    # randomization would otherwise make the winner nondeterministic.
    best_label, best_overlap = None, set()
    for label in sorted(labels):
        overlap = query_tokens & _tokenize(label)
        if len(overlap) > len(best_overlap):
            best_label, best_overlap = label, overlap
    if best_label is None:
        return None, query_tokens
    return best_label, query_tokens - best_overlap


def _keyword_match(keywords: set[str], predicate: str) -> bool:
    if not keywords:
        return True
    predicate_words = _tokenize(predicate)
    return any(kw[:4] == pw[:4] for kw in keywords for pw in predicate_words)


def run_query(
    query: str,
    *,
    hops: int,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    graph_path: Path = GRAPH_PATH,
) -> list[Claim]:
    corpus = load_corpus(corpus_dir)
    graph = load_graph(corpus, graph_path)
    all_claims = list(graph)

    if not all_claims:
        print(
            "[query] the graph is empty -- run `python -m cm.ingest <corpus_dir>` first",
            file=sys.stderr,
        )

    labels = _entity_labels(all_claims)
    seed, keywords = _find_seed(_tokenize(query), labels)
    if seed is None:
        return []

    seen_entities = {seed}
    frontier = {seed}
    seen_claim_ids: set[str] = set()
    results: list[Claim] = []

    for hop_index in range(hops):
        next_frontier: set[str] = set()
        for claim in all_claims:
            if claim.subject_id not in frontier or claim.id in seen_claim_ids:
                continue
            if hop_index == 0 and not _keyword_match(keywords, claim.predicate):
                continue
            results.append(claim)
            seen_claim_ids.add(claim.id)
            if claim.object not in seen_entities:
                next_frontier.add(claim.object)
        seen_entities |= next_frontier
        frontier = next_frontier
        if not frontier:
            break

    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m cm.query", description="n-hop traversal over the memory graph."
    )
    parser.add_argument("query", help="free-text query, e.g. 'acquisitions by Acme'")
    parser.add_argument("--hops", type=int, default=1, help="number of relation hops to traverse")
    args = parser.parse_args(argv)

    try:
        results = run_query(args.query, hops=args.hops)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)

    if not results:
        print("no matching entity found")
        return

    for claim in results:
        print(
            f"[{claim.status.upper()}] {claim.subject_id} --[{claim.predicate}]--> "
            f"{claim.object}  ({claim.source_doc})"
        )


if __name__ == "__main__":
    main()
