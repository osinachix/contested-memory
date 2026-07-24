"""Tests for cm.ingest that don't require an API call.

Exercises corpus loading, entity-label resolution, claim construction, and
the full --offline pipeline against a hand-crafted cache file standing in
for a real extractor response.
"""

import json

from cm.agents.extractor import ExtractedClaim
from cm.ingest import canonical_label, ingest, _to_claim
from cm.store import load_graph


def test_canonical_label_passes_through_when_no_alias():
    assert canonical_label("Acme Corp") == "Acme Corp"
    assert canonical_label("  Acme Corp  ") == "Acme Corp"


def test_to_claim_builds_asserted_claim_from_extracted():
    extracted = ExtractedClaim(
        subject="Acme Corp",
        predicate="acquired",
        object="Bellweather Ltd",
        source_span="Acme completed its purchase of Bellweather in March",
    )

    claim = _to_claim(extracted, "doc_04.txt")

    assert claim.subject_id == "Acme Corp"
    assert claim.predicate == "acquired"
    assert claim.object == "Bellweather Ltd"
    assert claim.source_doc == "doc_04.txt"
    assert claim.extracted_by == "extractor"
    assert claim.status == "asserted"
    assert claim.contests_id is None


def _write_cache(cache_dir, doc_id: str, claims: list[dict]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = {"doc_id": doc_id, "model": "test", "claims": claims}
    (cache_dir / f"{doc_id.removesuffix('.txt')}.extractor.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def test_ingest_offline_builds_graph_from_cache(tmp_path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "doc_01.txt").write_text(
        "Acme Corp is led by chief executive Miriam Osei.", encoding="utf-8"
    )

    cache_dir = tmp_path / "offline"
    _write_cache(
        cache_dir,
        "doc_01.txt",
        [
            {
                "subject": "Acme Corp",
                "predicate": "is led by chief executive",
                "object": "Miriam Osei",
                "source_span": "Acme Corp is led by chief executive Miriam Osei",
            }
        ],
    )

    graph_path = tmp_path / "graph.json"
    graph = ingest(corpus_dir, offline=True, graph_path=graph_path, cache_dir=cache_dir)

    assert len(graph) == 1
    claim = next(iter(graph))
    assert claim.subject_id == "Acme Corp"
    assert claim.object == "Miriam Osei"

    reloaded = load_graph({"doc_01.txt": (corpus_dir / "doc_01.txt").read_text(encoding="utf-8")}, graph_path)
    assert len(reloaded) == 1


def test_ingest_offline_drops_claim_with_non_verbatim_span(tmp_path, capsys):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "doc_01.txt").write_text("Acme Corp is a technology company.", encoding="utf-8")

    cache_dir = tmp_path / "offline"
    _write_cache(
        cache_dir,
        "doc_01.txt",
        [
            {
                "subject": "Acme Corp",
                "predicate": "acquired",
                "object": "A company nobody mentioned",
                "source_span": "this text does not appear in the document",
            }
        ],
    )

    graph = ingest(
        corpus_dir, offline=True, graph_path=tmp_path / "graph.json", cache_dir=cache_dir
    )

    assert len(graph) == 0
    assert "dropped claim" in capsys.readouterr().err


def test_ingest_offline_missing_cache_skips_document(tmp_path, capsys):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "doc_01.txt").write_text("Acme Corp is a technology company.", encoding="utf-8")

    graph = ingest(
        corpus_dir,
        offline=True,
        graph_path=tmp_path / "graph.json",
        cache_dir=tmp_path / "empty_cache",
    )

    assert len(graph) == 0
    assert "no cached extractor output" in capsys.readouterr().err
