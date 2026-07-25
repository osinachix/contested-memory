"""Tests for cm.conflicts, using a small synthetic graph built directly
from Claim objects -- no API calls, no agents involved.
"""

from cm.conflicts import _paragraph_locator, find_conflicts
from cm.graph import MemoryGraph
from cm.schema import Claim
from cm.store import save_graph

DOC_A_TEXT = (
    "Acme Corp is a technology holding company.\n\n"
    "Miriam Osei is the chief executive of Acme Corp.\n\n"
    "Acme Corp completed its purchase of Bellweather Ltd in March."
)
DOC_B_TEXT = "The Bellweather deal collapsed before completion, Acme Corp said Tuesday."

CORPUS = {"doc_a.txt": DOC_A_TEXT, "doc_b.txt": DOC_B_TEXT}


def build_graph_file(tmp_path):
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

    unrelated = Claim(
        subject_id="Acme Corp",
        predicate="is led by chief executive",
        object="Miriam Osei",
        source_doc="doc_a.txt",
        source_span="Miriam Osei is the chief executive of Acme Corp",
        extracted_by="extractor",
    )
    graph.append(unrelated)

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

    path = tmp_path / "graph.json"
    save_graph(graph, path)
    return path, original, contesting


def _corpus_dir(tmp_path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for name, text in CORPUS.items():
        (corpus_dir / name).write_text(text, encoding="utf-8")
    return corpus_dir


def test_paragraph_locator_finds_correct_paragraph():
    assert _paragraph_locator(DOC_A_TEXT, "technology holding company") == "§1"
    assert _paragraph_locator(DOC_A_TEXT, "chief executive of Acme Corp") == "§2"
    assert _paragraph_locator(DOC_A_TEXT, "purchase of Bellweather") == "§3"
    assert _paragraph_locator(DOC_A_TEXT, "not present anywhere") == "§?"


def test_find_conflicts_groups_contesting_claim_with_its_target(tmp_path):
    graph_path, original, contesting = build_graph_file(tmp_path)

    groups, corpus = find_conflicts(corpus_dir=_corpus_dir(tmp_path), graph_path=graph_path)

    assert len(groups) == 1
    target, contesters = groups[0]
    assert target.id == original.id
    assert [c.id for c in contesters] == [contesting.id]
    assert corpus["doc_a.txt"] == DOC_A_TEXT


def test_find_conflicts_excludes_uncontested_claims(tmp_path):
    graph_path, original, contesting = build_graph_file(tmp_path)

    groups, _ = find_conflicts(corpus_dir=_corpus_dir(tmp_path), graph_path=graph_path)

    contested_ids = {target.id for target, _ in groups} | {
        c.id for _, contesters in groups for c in contesters
    }
    # the unrelated "is led by chief executive" claim must not appear anywhere
    all_claim_predicates_in_groups = {
        c.predicate for target, contesters in groups for c in [target, *contesters]
    }
    assert "is led by chief executive" not in all_claim_predicates_in_groups
    assert len(contested_ids) == 2


def test_no_contested_claims_returns_empty_groups(tmp_path):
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
    path = tmp_path / "graph.json"
    save_graph(graph, path)

    groups, _ = find_conflicts(corpus_dir=_corpus_dir(tmp_path), graph_path=path)
    assert groups == []


def test_empty_graph_warns_distinctly_from_no_conflicts(tmp_path, capsys):
    """Regression test: an empty graph used to print the same 'no contested
    claims' as a genuinely conflict-free graph, with no way to tell
    'nothing ingested yet' from 'ingested, just no disagreement.'"""
    graph_path = tmp_path / "graph.json"  # never written -- load_graph returns empty

    groups, _ = find_conflicts(corpus_dir=_corpus_dir(tmp_path), graph_path=graph_path)

    assert groups == []
    assert "graph is empty" in capsys.readouterr().err
