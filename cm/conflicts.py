"""Pipeline stage: list every contested claim alongside the claim it
disputes, with both sources shown side by side.

CLI: `python -m cm.conflicts` (no arguments -- reads the default
data/corpus/ and data/graph.json).

Finds every claim with a non-null contests_id, groups it with the claim
it points at, and prints both -- their status, source document, paragraph
locator, and cited span -- without picking a winner. Both stay in the
graph; this command only makes the disagreement visible. Warns to stderr,
distinctly from "no contested claims", when the graph itself is empty --
nothing has been ingested yet is a different situation from a genuinely
conflict-free graph.
"""

import argparse
import sys
from pathlib import Path

from cm.schema import Claim
from cm.store import DEFAULT_CORPUS_DIR, GRAPH_PATH, load_corpus, load_graph


def _paragraph_locator(doc_text: str, span: str) -> str:
    for i, paragraph in enumerate(doc_text.split("\n\n"), start=1):
        if span in paragraph:
            return f"§{i}"
    return "§?"


def find_conflicts(
    *,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    graph_path: Path = GRAPH_PATH,
) -> tuple[list[tuple[Claim, list[Claim]]], dict[str, str]]:
    corpus = load_corpus(corpus_dir)
    graph = load_graph(corpus, graph_path)
    all_claims = list(graph)

    if not all_claims:
        print(
            "[conflicts] the graph is empty -- run `python -m cm.ingest <corpus_dir>` first",
            file=sys.stderr,
        )

    by_id = {c.id: c for c in all_claims}

    contesting_by_target: dict[str, list[Claim]] = {}
    for claim in all_claims:
        if claim.contests_id is not None and claim.contests_id in by_id:
            contesting_by_target.setdefault(claim.contests_id, []).append(claim)

    groups = [(by_id[target_id], contesters) for target_id, contesters in contesting_by_target.items()]
    return groups, corpus


def main(argv: list[str] | None = None) -> None:
    # Windows terminals often default stdout to a non-UTF-8 codepage, which
    # cannot encode the section marker or arrow used below.
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        prog="python -m cm.conflicts", description="List contested claims with both sources."
    )
    parser.parse_args(argv)

    try:
        groups, corpus = find_conflicts()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)

    if not groups:
        print("no contested claims")
        return

    for target, contesters in groups:
        print(f"CONTESTED  {target.subject_id} --[{target.predicate}]--> {target.object}")
        for claim in [target, *contesters]:
            locator = _paragraph_locator(corpus.get(claim.source_doc, ""), claim.source_span)
            print(f"  {claim.status:<10} {claim.source_doc} {locator}   \"{claim.source_span}\"")
        print("  → both retained; no resolution applied")
        print()


if __name__ == "__main__":
    main()
