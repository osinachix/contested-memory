"""Tests for cm.ingest that don't require an API call.

Exercises corpus loading, entity-label resolution, claim construction, and
the full --offline pipeline against a hand-crafted cache file standing in
for a real extractor response.
"""

import json

import pytest

import cm.ingest as ingest_module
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


def test_ingest_offline_corrupted_cache_skips_document_instead_of_crashing(tmp_path, capsys):
    """Regression test: a cache file that exists but isn't valid JSON used
    to raise json.JSONDecodeError uncaught, crashing the whole ingest run
    instead of just skipping the one bad document."""
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "doc_01.txt").write_text("Acme Corp is a technology company.", encoding="utf-8")
    (corpus_dir / "doc_02.txt").write_text("Bellweather Ltd is a cloud provider.", encoding="utf-8")

    cache_dir = tmp_path / "offline"
    cache_dir.mkdir()
    (cache_dir / "doc_01.extractor.json").write_text("{ this is not valid json", encoding="utf-8")
    _write_cache(
        cache_dir,
        "doc_02.txt",
        [
            {
                "subject": "Bellweather Ltd",
                "predicate": "is a",
                "object": "cloud provider",
                "source_span": "Bellweather Ltd is a cloud provider",
            }
        ],
    )

    graph = ingest(
        corpus_dir, offline=True, graph_path=tmp_path / "graph.json", cache_dir=cache_dir
    )

    assert len(graph) == 1
    assert next(iter(graph)).subject_id == "Bellweather Ltd"
    assert "doc_01.txt" in capsys.readouterr().err


def test_ingest_saves_incrementally_so_a_later_failure_doesnt_lose_earlier_work(
    tmp_path, monkeypatch
):
    """Regression test: a live extract() call failing on document N used to
    lose every already-ingested document 1..N-1, since save_graph() only
    ran once at the very end. It now saves after each document, so a later
    failure can't discard already-completed, already-paid-for work."""
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "doc_01.txt").write_text("Acme Corp is a technology company.", encoding="utf-8")
    (corpus_dir / "doc_02.txt").write_text("Bellweather Ltd is a cloud provider.", encoding="utf-8")

    def fake_extract(doc_id, text, *, cache_dir):
        if doc_id == "doc_02.txt":
            raise RuntimeError("simulated transient API failure")
        return [
            ExtractedClaim(
                subject="Acme Corp",
                predicate="is a",
                object="technology company",
                source_span="Acme Corp is a technology company",
            )
        ]

    monkeypatch.setattr(ingest_module, "extract", fake_extract)

    graph_path = tmp_path / "graph.json"
    with pytest.raises(RuntimeError):
        ingest_module.ingest(corpus_dir, graph_path=graph_path, cache_dir=tmp_path / "cache")

    corpus = {
        "doc_01.txt": (corpus_dir / "doc_01.txt").read_text(encoding="utf-8"),
        "doc_02.txt": (corpus_dir / "doc_02.txt").read_text(encoding="utf-8"),
    }
    reloaded = load_graph(corpus, graph_path)
    assert len(reloaded) == 1
    assert next(iter(reloaded)).subject_id == "Acme Corp"
