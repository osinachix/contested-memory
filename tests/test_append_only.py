"""Tests for the append-only invariant of `MemoryGraph`.

This is the project's central evidence: appending a claim that contests an
earlier one must leave the earlier one exactly as it was, both must remain
in the graph, insertion order must be preserved, and a `Claim` must refuse
to be mutated in place.
"""

import pytest
from pydantic import ValidationError

from cm.graph import InvalidClaimError, MemoryGraph
from cm.schema import Claim

CORPUS = {
    "doc_04.txt": "Acme completed its purchase of Bellweather in March.",
    "doc_11.txt": "Sources say the Bellweather deal collapsed before completion.",
}


def make_claim(**overrides) -> Claim:
    defaults = dict(
        subject_id="e-acme",
        predicate="acquired",
        object="Bellweather Ltd",
        source_doc="doc_04.txt",
        source_span="Acme completed its purchase of Bellweather in March.",
        extracted_by="extractor",
    )
    defaults.update(overrides)
    return Claim(**defaults)


def test_contesting_claim_leaves_original_unchanged_and_both_present():
    graph = MemoryGraph(CORPUS)

    original = make_claim()
    original_id = graph.append(original)

    contesting = make_claim(
        source_doc="doc_11.txt",
        source_span="the Bellweather deal collapsed before completion",
        extracted_by="verifier",
        status="contested",
        contests_id=original_id,
    )
    contesting_id = graph.append(contesting)

    # the original is unchanged
    fetched = graph.get(original_id)
    assert fetched is original
    assert fetched == original
    assert fetched.status == "asserted"

    # both are present
    assert original_id in graph
    assert contesting_id in graph
    assert len(graph) == 2

    # insertion order is preserved
    assert list(graph) == [original, contesting]


def test_mutating_a_claim_raises():
    claim = make_claim()
    with pytest.raises(ValidationError):
        claim.status = "confirmed"


def test_no_mutating_methods_besides_append():
    graph = MemoryGraph(CORPUS)
    for name in ("update", "delete", "set_status", "remove", "pop", "__setitem__"):
        assert not hasattr(graph, name), f"MemoryGraph must not expose {name!r}"


def test_duplicate_id_append_rejected():
    graph = MemoryGraph(CORPUS)
    claim = make_claim()
    graph.append(claim)

    with pytest.raises(InvalidClaimError):
        graph.append(claim)
    assert len(graph) == 1


def test_source_span_not_verbatim_in_document_rejected():
    graph = MemoryGraph(CORPUS)
    claim = make_claim(source_span="this text does not appear anywhere")

    with pytest.raises(InvalidClaimError):
        graph.append(claim)
    assert len(graph) == 0


def test_unknown_source_doc_rejected():
    graph = MemoryGraph(CORPUS)
    claim = make_claim(source_doc="doc_99.txt", source_span="whatever")

    with pytest.raises(InvalidClaimError):
        graph.append(claim)
    assert len(graph) == 0


def test_contests_id_must_reference_existing_claim():
    graph = MemoryGraph(CORPUS)
    claim = make_claim(status="contested", contests_id="does-not-exist")

    with pytest.raises(InvalidClaimError):
        graph.append(claim)
    assert len(graph) == 0


def test_append_returns_claim_id():
    graph = MemoryGraph(CORPUS)
    claim = make_claim()
    assert graph.append(claim) == claim.id
