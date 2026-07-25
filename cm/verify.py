"""Pipeline stage: graph -> verifier -> graph.

CLI: `python -m cm.verify` (runs against the default data/corpus/ and
data/graph.json written by cm.ingest), or `python -m cm.verify --offline`
to replay cached verifier responses instead of calling the API.

Judges every claim with status "asserted" and appends a new claim for
each verdict: confirmed, contested, or unverifiable. Claims are frozen and
the graph only appends, so a ruling can never be recorded by editing the
original claim in place -- the original stays exactly as extracted,
forever, and the ruling becomes its own new entry in the log.

For each asserted claim, first checks it against every *earlier* claim
(in ingestion order) that shares its subject, using verifier.compare --
this is what lets two different documents' claims about the same subject
disagree with each other; verifier.verify alone never sees a second
source. If no earlier same-subject claim contests it, falls back to
verifier.verify, which judges the claim only against its own cited span.
A contested ruling's contests_id always points at the specific earlier
claim it disagreed with.

Malformed or untrustworthy verifier output (InvalidRulingError), and in
--offline mode a missing or corrupted cache entry (FileNotFoundError,
json.JSONDecodeError), is dropped and logged to stderr for that one
comparison or claim; the rest of the run continues. The graph is saved
after every claim, not only at the end, so a later claim's failed API
call never discards rulings already recorded. Warns to stderr, distinctly
from the normal all-zero summary, when the graph itself is empty --
nothing has been ingested yet is a different situation from a run that
verified everything already.
"""

import argparse
import json
import sys
from pathlib import Path

from cm.agents.verifier import (
    InvalidRulingError,
    compare,
    load_cached_comparison,
    load_cached_ruling,
    verify,
)
from cm.agents.verifier import OFFLINE_DIR as VERIFIER_CACHE_DIR
from cm.schema import Claim
from cm.store import DEFAULT_CORPUS_DIR, GRAPH_PATH, load_corpus, load_graph, save_graph


def run_verification(
    *,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    graph_path: Path = GRAPH_PATH,
    offline: bool = False,
    cache_dir: Path = VERIFIER_CACHE_DIR,
) -> dict[str, int]:
    corpus = load_corpus(corpus_dir)
    graph = load_graph(corpus, graph_path)

    if len(graph) == 0:
        print(
            "[verify] the graph is empty -- run `python -m cm.ingest <corpus_dir>` first",
            file=sys.stderr,
        )

    asserted = [c for c in graph if c.status == "asserted"]
    counts = {"confirmed": 0, "contested": 0, "unverifiable": 0, "dropped": 0}

    for i, claim in enumerate(asserted):
        earlier_siblings = [c for c in asserted[:i] if c.subject_id == claim.subject_id]

        ruling = None
        contests: Claim | None = None
        for sibling in earlier_siblings:
            try:
                if offline:
                    cmp_ruling = load_cached_comparison(claim, sibling, cache_dir)
                else:
                    cmp_ruling = compare(claim, sibling, cache_dir=cache_dir)
            except (InvalidRulingError, FileNotFoundError, json.JSONDecodeError) as exc:
                print(
                    f"[verify] dropped comparison {claim.id[:8]} vs {sibling.id[:8]}: {exc}",
                    file=sys.stderr,
                )
                continue
            if cmp_ruling.status == "contested":
                ruling, contests = cmp_ruling, sibling
                break

        if ruling is None:
            try:
                if offline:
                    ruling = load_cached_ruling(claim, cache_dir)
                else:
                    ruling = verify(claim, cache_dir=cache_dir)
            except (InvalidRulingError, FileNotFoundError, json.JSONDecodeError) as exc:
                print(f"[verify] dropped ruling for claim {claim.id[:8]}: {exc}", file=sys.stderr)
                counts["dropped"] += 1
                continue

        new_claim = Claim(
            subject_id=claim.subject_id,
            predicate=claim.predicate,
            object=claim.object,
            source_doc=claim.source_doc,
            source_span=ruling.source_span or claim.source_span,
            extracted_by="verifier",
            status=ruling.status,
            contests_id=contests.id if contests else None,
        )
        graph.append(new_claim)
        counts[ruling.status] += 1

        note = f" (contests {contests.source_doc})" if contests else ""
        print(f"{claim.source_doc}: {claim.subject_id} -- {ruling.status}{note}")

        # Save after every claim, not just at the end: if a later claim's
        # live API call fails, every ruling recorded so far is already on
        # disk rather than lost with the whole run.
        save_graph(graph, graph_path)

    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m cm.verify",
        description="Verify every asserted claim in the memory graph.",
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="replay cached verifier output instead of calling the API",
    )
    args = parser.parse_args(argv)

    try:
        counts = run_verification(offline=args.offline)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)

    print(
        f"\nconfirmed: {counts['confirmed']}  contested: {counts['contested']}  "
        f"unverifiable: {counts['unverifiable']}  dropped: {counts['dropped']}"
    )


if __name__ == "__main__":
    main()
