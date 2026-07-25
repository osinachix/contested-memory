"""Tests for cm.query's n-hop traversal, using a small synthetic graph
built directly from Claim objects -- no API calls, no agents involved.
"""

from cm.graph import MemoryGraph
from cm.schema import Claim
from cm.store import save_graph

CORPUS = {
    "doc_a.txt": "Acme Corp acquired Bellweather Ltd, a cloud provider.",
    "doc_b.txt": "Bellweather Ltd uses Cascadia Networks for its data centers.",
    "doc_c.txt": "Acme Corp is led by chief executive Miriam Osei.",
}


def build_graph_file(tmp_path):
    graph = MemoryGraph(CORPUS)
    graph.append(
        Claim(
            subject_id="Acme Corp",
            predicate="acquired",
            object="Bellweather Ltd",
            source_doc="doc_a.txt",
            source_span="Acme Corp acquired Bellweather Ltd",
            extracted_by="extractor",
        )
    )
    graph.append(
        Claim(
            subject_id="Bellweather Ltd",
            predicate="uses",
            object="Cascadia Networks",
            source_doc="doc_b.txt",
            source_span="Bellweather Ltd uses Cascadia Networks",
            extracted_by="extractor",
        )
    )
    graph.append(
        Claim(
            subject_id="Acme Corp",
            predicate="is led by chief executive",
            object="Miriam Osei",
            source_doc="doc_c.txt",
            source_span="Acme Corp is led by chief executive Miriam Osei",
            extracted_by="extractor",
        )
    )
    path = tmp_path / "graph.json"
    save_graph(graph, path)
    return path


def _run(tmp_path, query, hops):
    from cm.query import run_query

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for name, text in CORPUS.items():
        (corpus_dir / name).write_text(text, encoding="utf-8")

    graph_path = build_graph_file(tmp_path)
    return run_query(query, hops=hops, corpus_dir=corpus_dir, graph_path=graph_path)


def test_finds_seed_entity_from_partial_name(tmp_path):
    results = _run(tmp_path, "acquisitions by Acme", hops=1)
    assert len(results) == 1
    assert results[0].predicate == "acquired"


def test_no_matching_entity_returns_empty(tmp_path):
    results = _run(tmp_path, "something about Nordling", hops=1)
    assert results == []


def test_two_hop_traversal_follows_object_into_next_subject(tmp_path):
    results = _run(tmp_path, "acquisitions by Acme", hops=2)
    predicates = {c.predicate for c in results}
    assert "acquired" in predicates
    assert "uses" in predicates


def test_first_hop_keyword_filter_excludes_unrelated_claims(tmp_path):
    results = _run(tmp_path, "acquisitions by Acme", hops=1)
    objects = {c.object for c in results}
    assert "Miriam Osei" not in objects


def test_unfiltered_query_returns_all_claims_for_entity(tmp_path):
    results = _run(tmp_path, "Acme Corp", hops=1)
    predicates = {c.predicate for c in results}
    assert predicates == {"acquired", "is led by chief executive"}


def test_empty_graph_warns_distinctly_from_no_match(tmp_path, capsys):
    """Regression test: querying an empty graph used to print the same
    'no matching entity found' as a genuine no-match, with no way to tell
    'nothing ingested yet' from 'ingested, just doesn't match'."""
    from cm.query import run_query

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    graph_path = tmp_path / "graph.json"  # never written -- load_graph returns empty

    results = run_query("anything", hops=1, corpus_dir=corpus_dir, graph_path=graph_path)

    assert results == []
    assert "graph is empty" in capsys.readouterr().err


def test_find_seed_breaks_ties_deterministically():
    """Regression test: _find_seed used to iterate over an unordered set,
    so an ambiguous query could pick a different 'winning' entity on
    different runs (Python randomizes string hashing per process). It now
    sorts first, so the same tie always resolves the same way."""
    from cm.query import _find_seed

    labels = {"Vantree Networks", "Cascadia Networks", "Acme Networks"}
    query_tokens = {"networks"}

    for _ in range(20):
        seed, _ = _find_seed(query_tokens, labels)
        assert seed == "Acme Networks"
