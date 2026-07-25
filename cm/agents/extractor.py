"""Extractor agent: document text in, asserted (subject, predicate, object)
triples out.

Takes a document id and its full text. Returns a list of `ExtractedClaim` --
one per relation the document explicitly and directly states, each carrying
the exact verbatim span it was drawn from. Emits nothing where a relation is
not stated: absence in the source is a finding, not a gap to fill.

Raw model output is cached to data/offline/<doc_id>.extractor.json as it is
produced. Output that fails validation against `ExtractedClaim` is dropped
and logged to stderr, never repaired or retried.
"""

import json
import os
import sys
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError

EXTRACTOR_MODEL = "claude-haiku-4-5-20251001"

OFFLINE_DIR = Path(__file__).resolve().parents[2] / "data" / "offline"

EXTRACTOR_SYSTEM_PROMPT = """You are a claims extractor. You read one document at a time and extract every (subject, predicate, object) relation the document explicitly and directly states.

Rules, follow them exactly:

1. Extract a relation only if the document states it directly, in a single explicit statement. Do not combine information from two different sentences into one claim. Do not resolve implications, and do not infer what is "probably" true or fill in a plausible-sounding gap.

2. If the document does not state a relation, do not emit a claim for it. Absence is a valid and expected outcome. An empty result for a document is correct if the document contains no explicit relational statements of the kind you are looking for.

3. source_span must be an exact, word-for-word, character-for-character substring copied from the document text you were given. Do not paraphrase, summarize, correct grammar, or alter punctuation or whitespace. If you cannot copy a span verbatim from the document to support a claim, do not emit that claim.

4. subject and object should be the entity names or values as they are referred to in the source span (e.g. "Acme Corp", not "the company" or "it").

5. Report your results using the record_claims tool. Call it exactly once, even if you find zero claims."""

EXTRACTOR_USER_TEMPLATE = "Document id: {doc_id}\n\n{text}"

RECORD_CLAIMS_TOOL = {
    "name": "record_claims",
    "description": (
        "Record every explicitly stated (subject, predicate, object) claim "
        "found in the document, each with its verbatim supporting span."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "subject": {"type": "string"},
                        "predicate": {"type": "string"},
                        "object": {"type": "string"},
                        "source_span": {"type": "string"},
                    },
                    "required": ["subject", "predicate", "object", "source_span"],
                },
            },
        },
        "required": ["claims"],
    },
}


class ExtractedClaim(BaseModel):
    """One asserted (subject, predicate, object) triple with its verbatim span.

    Deliberately lighter than `Claim`: the extractor does not resolve entity
    ids or attach provenance metadata. That happens once the caller matches
    `subject`/`object` against the entity graph and knows the document id.
    """

    model_config = ConfigDict(extra="forbid")

    subject: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    object: str = Field(min_length=1)
    source_span: str = Field(min_length=1)


def _client() -> Anthropic:
    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set; add it to .env")
    return Anthropic(api_key=api_key)


def _cache_path(doc_id: str, cache_dir: Path) -> Path:
    return cache_dir / f"{Path(doc_id).stem}.extractor.json"


def _write_cache(doc_id: str, raw_claims: list[dict], cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = {"doc_id": doc_id, "model": EXTRACTOR_MODEL, "claims": raw_claims}
    _cache_path(doc_id, cache_dir).write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def _validate_claims(raw_claims: list[dict], doc_id: str) -> list[ExtractedClaim]:
    validated: list[ExtractedClaim] = []
    for raw in raw_claims:
        try:
            validated.append(ExtractedClaim(**raw))
        except ValidationError as exc:
            print(
                f"[extractor] dropped malformed claim from {doc_id}: {exc}",
                file=sys.stderr,
            )
    return validated


def load_cached(doc_id: str, cache_dir: Path = OFFLINE_DIR) -> list[ExtractedClaim]:
    """Replay a previously cached extractor response instead of calling the API.

    Used by `cm.ingest --offline`. Raises FileNotFoundError if no cached
    response exists for this document.
    """
    path = _cache_path(doc_id, cache_dir)
    if not path.exists():
        raise FileNotFoundError(f"no cached extractor output for {doc_id} at {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return _validate_claims(payload.get("claims", []), doc_id)


def extract(
    doc_id: str,
    text: str,
    *,
    client: Anthropic | None = None,
    cache_dir: Path = OFFLINE_DIR,
) -> list[ExtractedClaim]:
    """Extract asserted claims from one document's text."""
    client = client or _client()

    response = client.messages.create(
        model=EXTRACTOR_MODEL,
        max_tokens=4096,
        system=EXTRACTOR_SYSTEM_PROMPT,
        tools=[RECORD_CLAIMS_TOOL],
        tool_choice={"type": "tool", "name": "record_claims"},
        messages=[
            {
                "role": "user",
                "content": EXTRACTOR_USER_TEMPLATE.format(doc_id=doc_id, text=text),
            }
        ],
    )

    raw_claims: list[dict] = []
    tool_call_found = False
    for block in response.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "record_claims":
            tool_call_found = True
            raw_claims = block.input.get("claims", [])
            break

    if not tool_call_found:
        print(
            f"[extractor] no record_claims tool call in response for {doc_id}; dropping",
            file=sys.stderr,
        )

    _write_cache(doc_id, raw_claims, cache_dir)

    return _validate_claims(raw_claims, doc_id)
