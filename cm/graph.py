"""The append-only claim store.

Takes a corpus (a mapping of `source_doc` -> full document text, fixed at
construction) and, via `append`, a stream of `Claim` objects to add to the
graph. Returns nothing from the class itself; `append` returns the id of the
claim it just wrote.

`MemoryGraph` has exactly one mutating method: `append`. There is no update,
delete, or set_status -- a correction is a new claim with `contests_id`
pointing at the one it disputes, and both remain in the log, in order,
forever. See the append-only policy in CLAUDE.md.
"""

from cm.schema import Claim


class InvalidClaimError(Exception):
    """Raised by `MemoryGraph.append` when a claim fails to enter the graph.

    Covers: an id already present in the graph, a `source_doc` not in the
    corpus, a `source_span` that is not a verbatim substring of that
    document, and a `contests_id` that does not reference an existing claim.
    Callers should catch this specifically to log-and-drop a bad claim
    without masking unrelated bugs.
    """


class MemoryGraph:
    """An in-memory, append-only log of claims."""

    def __init__(self, corpus: dict[str, str]) -> None:
        self._corpus: dict[str, str] = dict(corpus)
        self._claims: dict[str, Claim] = {}

    def append(self, claim: Claim) -> str:
        """Validate and add one claim to the graph. Returns the claim's id."""
        if claim.id in self._claims:
            raise InvalidClaimError(f"claim id already present in graph: {claim.id}")

        document = self._corpus.get(claim.source_doc)
        if document is None:
            raise InvalidClaimError(f"unknown source document: {claim.source_doc!r}")

        if claim.source_span not in document:
            raise InvalidClaimError(
                f"source_span not found verbatim in {claim.source_doc!r}: "
                f"{claim.source_span!r}"
            )

        if claim.contests_id is not None and claim.contests_id not in self._claims:
            raise InvalidClaimError(
                f"contests_id references a claim not in the graph: {claim.contests_id}"
            )

        self._claims[claim.id] = claim
        return claim.id

    def get(self, claim_id: str) -> Claim | None:
        return self._claims.get(claim_id)

    def __contains__(self, claim_id: str) -> bool:
        return claim_id in self._claims

    def __len__(self) -> int:
        return len(self._claims)

    def __iter__(self):
        return iter(self._claims.values())
