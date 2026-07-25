"""Read/write the graph snapshot used to hand claim state between the
separate cm.ingest / cm.verify / cm.query / cm.conflicts CLI invocations.

MemoryGraph is in-memory only and each of those commands runs as its own
process, so something has to carry claim state from one to the next. This
is flat JSON serialization for that hand-off -- not a database, no query
engine, no schema migrations. Takes a MemoryGraph and a path; writes the
claims, in append order, as plain JSON, atomically (temp file + rename).
Takes a path and a corpus; returns a MemoryGraph rebuilt claim by claim
through the graph's own append(), so every append-time check (verbatim
span, no duplicate ids, contests_id integrity) still runs on load, not
just on the original write.

Also holds the default corpus/graph locations the read-only commands
(query, conflicts) and verify fall back to, since their CLI signatures
take no path arguments.
"""

import json
from pathlib import Path

from cm.graph import MemoryGraph
from cm.schema import Claim

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CORPUS_DIR = _PROJECT_ROOT / "data" / "corpus"
GRAPH_PATH = _PROJECT_ROOT / "data" / "graph.json"


def load_corpus(corpus_dir: Path) -> dict[str, str]:
    """Read every .txt file in corpus_dir into {filename: text}."""
    return {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(corpus_dir.glob("*.txt"))
    }


def save_graph(graph: MemoryGraph, path: Path = GRAPH_PATH) -> None:
    """Write the graph to `path`, atomically.

    Writes to a temp file in the same directory and renames it into place,
    so a process killed mid-write (disk full, interrupted run) can never
    leave `path` holding truncated, unparseable JSON -- readers see either
    the previous complete snapshot or the new one, never a partial one.
    """
    records = [claim.model_dump(mode="json") for claim in graph]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def load_graph(corpus: dict[str, str], path: Path = GRAPH_PATH) -> MemoryGraph:
    graph = MemoryGraph(corpus)
    if not path.exists():
        return graph
    records = json.loads(path.read_text(encoding="utf-8"))
    for record in records:
        graph.append(Claim(**record))
    return graph
