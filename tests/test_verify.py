"""Tests for cm.verify's orchestration logic: the directional
earlier-siblings comparison that lets two documents' claims disagree, and
the append-a-claim-per-ruling behavior. The verifier agent itself is
stubbed out (monkeypatched, or replayed from a hand-written cache) so this
runs without an API call -- only the pipeline logic in cm.verify is under
test here.
"""

import json

import pytest

import cm.verify as verify_module
from cm.agents.verifier import VerifierRuling
from cm.graph import MemoryGraph
from cm.schema import Claim
from cm.store import load_graph, save_graph

CORPUS = {
    "doc_01.txt": "Miriam Osei is the chief executive of Acme Corp.",
    "doc_04.txt": "Acme completed its purchase of Bellweather in March.",
    "doc_11.txt": "The Bellweather deal collapsed before completion, Acme Corp said.",
}


def build_asserted_graph(tmp_path):
    graph = MemoryGraph(CORPUS)
    ceo_claim = Claim(
        subject_id="Acme Corp",
        predicate="is led by chief executive",
        object="Miriam Osei",
        source_doc="doc_01.txt",
        source_span="Miriam Osei is the chief executive of Acme Corp",
        extracted_by="extractor",
    )
    graph.append(ceo_claim)

    completed_claim = Claim(
        subject_id="Acme Corp",
        predicate="acquired",
        object="Bellweather Ltd",
        source_doc="doc_04.txt",
        source_span="Acme completed its purchase of Bellweather in March",
        extracted_by="extractor",
    )
    graph.append(completed_claim)

    collapsed_claim = Claim(
        subject_id="Acme Corp",
        predicate="failed to acquire",
        object="Bellweather Ltd",
        source_doc="doc_11.txt",
        source_span="The Bellweather deal collapsed before completion",
        extracted_by="extractor",
    )
    graph.append(collapsed_claim)

    path = tmp_path / "graph.json"
    save_graph(graph, path)
    return path, ceo_claim, completed_claim, collapsed_claim


def fake_verify(claim, **kwargs):
    """Every claim confirms in isolation -- its own span always supports it."""
    return VerifierRuling(status="confirmed")


def fake_compare(claim, sibling, **kwargs):
    """Only the doc_04/doc_11 pair actually disagrees; everything else
    sharing a subject is simply an unrelated fact."""
    if claim.source_doc == "doc_11.txt" and sibling.source_doc == "doc_04.txt":
        return VerifierRuling(status="contested", source_span="deal collapsed before completion")
    return VerifierRuling(status="unverifiable")


def test_verify_reproduces_the_planted_contradiction(tmp_path, monkeypatch):
    graph_path, ceo_claim, completed_claim, collapsed_claim = build_asserted_graph(tmp_path)

    monkeypatch.setattr(verify_module, "verify", fake_verify)
    monkeypatch.setattr(verify_module, "compare", fake_compare)

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for name, text in CORPUS.items():
        (corpus_dir / name).write_text(text, encoding="utf-8")

    counts = verify_module.run_verification(corpus_dir=corpus_dir, graph_path=graph_path)

    assert counts == {"confirmed": 2, "contested": 1, "unverifiable": 0, "dropped": 0}

    graph = load_graph(CORPUS, graph_path)
    all_claims = list(graph)

    # originals are untouched
    assert ceo_claim in all_claims
    assert completed_claim in all_claims
    assert collapsed_claim in all_claims

    contested = [c for c in all_claims if c.status == "contested"]
    assert len(contested) == 1
    assert contested[0].contests_id == completed_claim.id
    assert contested[0].source_doc == "doc_11.txt"
    assert contested[0].source_span == "deal collapsed before completion"

    confirmed = [c for c in all_claims if c.status == "confirmed"]
    assert len(confirmed) == 2
    confirmed_docs = {c.source_doc for c in confirmed}
    assert confirmed_docs == {"doc_01.txt", "doc_04.txt"}


def test_verify_is_directional_earlier_claim_never_contests_later_one(tmp_path, monkeypatch):
    """completed_claim (doc_04) is processed before collapsed_claim (doc_11)
    exists as a ruled sibling, so it must never itself end up contested."""
    graph_path, ceo_claim, completed_claim, collapsed_claim = build_asserted_graph(tmp_path)

    monkeypatch.setattr(verify_module, "verify", fake_verify)
    monkeypatch.setattr(verify_module, "compare", fake_compare)

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for name, text in CORPUS.items():
        (corpus_dir / name).write_text(text, encoding="utf-8")

    verify_module.run_verification(corpus_dir=corpus_dir, graph_path=graph_path)

    graph = load_graph(CORPUS, graph_path)
    doc_04_rulings = [c for c in graph if c.source_doc == "doc_04.txt" and c.extracted_by == "verifier"]
    assert len(doc_04_rulings) == 1
    assert doc_04_rulings[0].status == "confirmed"


def _write_ruling_cache(cache_dir, cache_key: str, ruling: dict) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = {"claim_id": cache_key, "model": "test", "ruling": ruling}
    (cache_dir / f"{cache_key}.verifier.json").write_text(json.dumps(payload), encoding="utf-8")


def test_verify_offline_replays_cached_rulings_without_api_calls(tmp_path):
    """Same doc_01/doc_04/doc_11 scenario, but every verifier call is
    replayed from a hand-written cache instead of a live API call or a
    monkeypatched function -- this is what --offline actually exercises."""
    graph_path, ceo_claim, completed_claim, collapsed_claim = build_asserted_graph(tmp_path)

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for name, text in CORPUS.items():
        (corpus_dir / name).write_text(text, encoding="utf-8")

    cache_dir = tmp_path / "offline"
    # ceo_claim: no earlier siblings -> single-span verify() cache only
    _write_ruling_cache(cache_dir, ceo_claim.id, {"status": "confirmed"})
    # completed_claim: compared against ceo_claim (unrelated) -> falls back to verify()
    _write_ruling_cache(cache_dir, f"{completed_claim.id}__vs__{ceo_claim.id}", {"status": "unverifiable"})
    _write_ruling_cache(cache_dir, completed_claim.id, {"status": "confirmed"})
    # collapsed_claim: compared against ceo_claim (unrelated), then against
    # completed_claim (contested) -- stops there, verify() cache unused
    _write_ruling_cache(cache_dir, f"{collapsed_claim.id}__vs__{ceo_claim.id}", {"status": "unverifiable"})
    _write_ruling_cache(
        cache_dir,
        f"{collapsed_claim.id}__vs__{completed_claim.id}",
        {"status": "contested", "source_span": "deal collapsed before completion"},
    )

    counts = verify_module.run_verification(
        corpus_dir=corpus_dir, graph_path=graph_path, offline=True, cache_dir=cache_dir
    )

    assert counts == {"confirmed": 2, "contested": 1, "unverifiable": 0, "dropped": 0}

    graph = load_graph(CORPUS, graph_path)
    contested = [c for c in graph if c.status == "contested"]
    assert len(contested) == 1
    assert contested[0].contests_id == completed_claim.id
    assert contested[0].source_doc == "doc_11.txt"


def test_verify_offline_corrupted_cache_drops_claim_instead_of_crashing(tmp_path, capsys):
    """Regression test: a cache file that exists but isn't valid JSON used
    to raise json.JSONDecodeError uncaught, crashing the whole verify run
    instead of just dropping the one bad claim."""
    graph_path, ceo_claim, completed_claim, collapsed_claim = build_asserted_graph(tmp_path)

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for name, text in CORPUS.items():
        (corpus_dir / name).write_text(text, encoding="utf-8")

    cache_dir = tmp_path / "offline"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # ceo_claim has no earlier siblings, so it goes straight to its own
    # single-span ruling cache -- corrupt exactly that file.
    (cache_dir / f"{ceo_claim.id}.verifier.json").write_text("not valid json {{{", encoding="utf-8")

    _write_ruling_cache(cache_dir, f"{completed_claim.id}__vs__{ceo_claim.id}", {"status": "unverifiable"})
    _write_ruling_cache(cache_dir, completed_claim.id, {"status": "confirmed"})
    _write_ruling_cache(cache_dir, f"{collapsed_claim.id}__vs__{ceo_claim.id}", {"status": "unverifiable"})
    _write_ruling_cache(
        cache_dir,
        f"{collapsed_claim.id}__vs__{completed_claim.id}",
        {"status": "contested", "source_span": "deal collapsed before completion"},
    )

    counts = verify_module.run_verification(
        corpus_dir=corpus_dir, graph_path=graph_path, offline=True, cache_dir=cache_dir
    )

    # ceo_claim dropped (corrupted cache); the other two still process fine
    assert counts == {"confirmed": 1, "contested": 1, "unverifiable": 0, "dropped": 1}
    assert ceo_claim.id[:8] in capsys.readouterr().err


def test_verify_offline_missing_cache_drops_claim(tmp_path, capsys):
    graph_path, ceo_claim, completed_claim, collapsed_claim = build_asserted_graph(tmp_path)

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for name, text in CORPUS.items():
        (corpus_dir / name).write_text(text, encoding="utf-8")

    counts = verify_module.run_verification(
        corpus_dir=corpus_dir,
        graph_path=graph_path,
        offline=True,
        cache_dir=tmp_path / "empty_cache",
    )

    # every claim's cache is missing: siblings comparisons are dropped and
    # logged, then the single-span fallback is also missing and dropped
    assert counts == {"confirmed": 0, "contested": 0, "unverifiable": 0, "dropped": 3}
    assert "no cached" in capsys.readouterr().err


def test_verify_saves_incrementally_so_a_later_failure_doesnt_lose_earlier_rulings(
    tmp_path, monkeypatch
):
    """Regression test: a live verify()/compare() call failing on a later
    claim used to lose every ruling already recorded for earlier claims,
    since save_graph() only ran once at the very end. It now saves after
    each claim, so a later failure can't discard rulings already made."""
    graph_path, ceo_claim, completed_claim, collapsed_claim = build_asserted_graph(tmp_path)

    def failing_verify(claim, **kwargs):
        if claim.id == collapsed_claim.id:
            raise RuntimeError("simulated transient API failure")
        return VerifierRuling(status="confirmed")

    def failing_compare(claim, sibling, **kwargs):
        if claim.id == collapsed_claim.id:
            raise RuntimeError("simulated transient API failure")
        return VerifierRuling(status="unverifiable")

    monkeypatch.setattr(verify_module, "verify", failing_verify)
    monkeypatch.setattr(verify_module, "compare", failing_compare)

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for name, text in CORPUS.items():
        (corpus_dir / name).write_text(text, encoding="utf-8")

    with pytest.raises(RuntimeError):
        verify_module.run_verification(corpus_dir=corpus_dir, graph_path=graph_path)

    graph = load_graph(CORPUS, graph_path)
    rulings = [c for c in graph if c.extracted_by == "verifier"]
    # ceo_claim and completed_claim were fully processed -- and saved --
    # before collapsed_claim's compare() call raised
    assert len(rulings) == 2
    assert {c.source_doc for c in rulings} == {"doc_01.txt", "doc_04.txt"}


def test_empty_graph_warns_distinctly_from_zero_summary(tmp_path, capsys):
    """Regression test: verifying an empty graph used to print the same
    all-zero summary as a run that genuinely verified everything already,
    with no way to tell 'nothing ingested yet' from 'nothing left to do.'"""
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    graph_path = tmp_path / "graph.json"  # never written -- load_graph returns empty

    counts = verify_module.run_verification(corpus_dir=corpus_dir, graph_path=graph_path)

    assert counts == {"confirmed": 0, "contested": 0, "unverifiable": 0, "dropped": 0}
    assert "graph is empty" in capsys.readouterr().err
