"""Tests for the data/graph.json save/load round trip."""

from cm.graph import MemoryGraph
from cm.schema import Claim
from cm.store import load_corpus, load_graph, save_graph

CORPUS = {
    "doc_a.txt": "Acme Corp completed its purchase of Bellweather Ltd in March.",
    "doc_b.txt": "The Bellweather deal collapsed before completion, Acme Corp said.",
}


def make_graph() -> MemoryGraph:
    graph = MemoryGraph(CORPUS)
    original = Claim(
        subject_id="Acme Corp",
        predicate="acquired",
        object="Bellweather Ltd",
        source_doc="doc_a.txt",
        source_span="completed its purchase of Bellweather Ltd in March",
        extracted_by="extractor",
    )
    graph.append(original)

    contesting = Claim(
        subject_id="Acme Corp",
        predicate="acquired",
        object="Bellweather Ltd",
        source_doc="doc_b.txt",
        source_span="The Bellweather deal collapsed before completion",
        extracted_by="verifier",
        status="contested",
        contests_id=original.id,
    )
    graph.append(contesting)
    return graph


def test_save_and_load_round_trip(tmp_path):
    graph = make_graph()
    path = tmp_path / "graph.json"

    save_graph(graph, path)
    reloaded = load_graph(CORPUS, path)

    assert len(reloaded) == len(graph)
    assert list(reloaded) == list(graph)


def test_load_graph_missing_path_returns_empty_graph(tmp_path):
    reloaded = load_graph(CORPUS, tmp_path / "does_not_exist.json")
    assert len(reloaded) == 0


def test_load_corpus_reads_txt_files(tmp_path):
    (tmp_path / "doc_01.txt").write_text("hello world", encoding="utf-8")
    (tmp_path / "doc_02.txt").write_text("goodbye world", encoding="utf-8")
    (tmp_path / "notes.md").write_text("ignored", encoding="utf-8")

    corpus = load_corpus(tmp_path)

    assert corpus == {"doc_01.txt": "hello world", "doc_02.txt": "goodbye world"}


def test_save_graph_writes_no_leftover_temp_file(tmp_path):
    """save_graph writes via a temp file + rename for atomicity; after a
    successful save, nothing but the final file should remain."""
    graph = make_graph()
    path = tmp_path / "graph.json"

    save_graph(graph, path)

    assert path.exists()
    assert list(tmp_path.iterdir()) == [path]


def test_save_graph_overwrite_leaves_valid_json_on_success(tmp_path):
    """A second save (simulating an incremental re-save after more claims
    were appended) must fully replace the prior file, not corrupt it."""
    path = tmp_path / "graph.json"

    graph = MemoryGraph(CORPUS)
    graph.append(
        Claim(
            subject_id="Acme Corp",
            predicate="acquired",
            object="Bellweather Ltd",
            source_doc="doc_a.txt",
            source_span="completed its purchase of Bellweather Ltd in March",
            extracted_by="extractor",
        )
    )
    save_graph(graph, path)
    assert len(load_graph(CORPUS, path)) == 1

    graph = make_graph()  # now has 2 claims
    save_graph(graph, path)
    assert len(load_graph(CORPUS, path)) == 2
