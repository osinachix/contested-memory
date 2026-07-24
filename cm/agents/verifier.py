"""Verifier agent: judges claims against cited text, never against outside
knowledge or the extractor's reasoning.

Two entry points:

`verify(claim)` judges a single claim against nothing but its own cited
`source_span`. A contested ruling can only ever quote text drawn from
within that same span -- it has no other text available to quote from.
This catches claims that misread their own citation.

`compare(claim, sibling)` judges a claim against one earlier claim about
the same subject already in the graph, using both claims' own cited spans.
This is what lets two different documents' claims about the same subject
disagree -- `verify` alone cannot, since it never sees a second source. A
contested ruling here quotes from `claim`'s own span (the new evidence),
never the sibling's.

In both cases the verifier never sees the extractor's reasoning or its
other outputs for the document. Malformed output, and any contested
ruling whose source_span is not a verbatim substring of the span it was
entitled to quote from, is rejected -- never repaired or retried. Raw
model output is cached to data/offline/ as it is produced.

`load_cached_ruling` and `load_cached_comparison` replay those cached
responses instead of calling the API, for `cm.verify --offline`.
"""

import json
import os
from pathlib import Path
from typing import Literal

from anthropic import Anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from cm.schema import Claim

VERIFIER_MODEL = "claude-haiku-4-5-20251001"

OFFLINE_DIR = Path(__file__).resolve().parents[2] / "data" / "offline"

VERIFIER_SYSTEM_PROMPT = """You are a claims verifier. You will be given a single claim, expressed as a (subject, predicate, object) relation, and the exact span of text that was cited as support for it. Nothing else.

Rules, follow them exactly:

1. Rule "confirmed" if the cited span directly and explicitly states the relation as claimed.

2. Rule "contested" if the cited span's actual content contradicts the relation as claimed - for example, it says a deal did not go through, was reversed, or gives a figure different from the one in the claim. When you rule contested, you must quote, verbatim, the exact substring of the cited span that shows the contradiction, in source_span. Do not paraphrase it. Do not quote anything that is not literally present in the span you were given - you have no other source to draw from.

3. Rule "unverifiable" if the cited span neither clearly supports nor clearly contradicts the claim. This is a correct, expected answer whenever the span is ambiguous, off-topic, or too vague to judge either way - it is not a failure.

4. You have no information beyond the claim and the cited span. Do not use outside knowledge about whether the claim is true or plausible; judge only what the span itself says.

5. Report your ruling using the record_ruling tool, exactly once."""

VERIFIER_USER_TEMPLATE = (
    "Claim: ({subject}, {predicate}, {object})\n\nCited span:\n{source_span}"
)

COMPARE_SYSTEM_PROMPT = """You are a claims verifier. You will be given two claims about the same subject: a NEW claim being verified, and an EXISTING claim already accepted into the memory graph. Each claim is a (subject, predicate, object) relation with the exact span of text that was cited as its support.

Your job is to judge how the new claim relates to the existing one, using only what the two cited spans literally say - not outside knowledge.

Rules, follow them exactly:

1. Rule "confirmed" if the new claim's cited span is consistent with and corroborates the existing claim - both describe the same real-world outcome.

2. Rule "contested" if the new claim's cited span describes an outcome that contradicts the existing claim - for example, one says a deal completed and the other says it collapsed, or they give different figures for what should be the same fact. When you rule contested, you must quote, verbatim, the exact substring of the NEW claim's cited span (not the existing claim's) that shows the contradiction, in source_span. Do not paraphrase it, and do not quote anything not literally present in the new claim's span.

3. Rule "unverifiable" if the relationship between the two claims is unclear, or if despite sharing a subject they are not actually about the same underlying fact - this is the correct answer for most same-subject pairs, since most claims about a shared subject are simply about different things.

4. Use only the two cited spans given to you. Do not use outside knowledge about which claim is more likely to be true.

5. Report your ruling using the record_ruling tool, exactly once."""

COMPARE_USER_TEMPLATE = (
    "New claim: ({new_subject}, {new_predicate}, {new_object})\n"
    "New claim's cited span:\n{new_source_span}\n\n"
    "Existing claim: ({existing_subject}, {existing_predicate}, {existing_object})\n"
    "Existing claim's cited span:\n{existing_source_span}"
)

RECORD_RULING_TOOL = {
    "name": "record_ruling",
    "description": (
        "Record the verifier's ruling on whether the cited span supports the claim."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["confirmed", "contested", "unverifiable"],
            },
            "source_span": {
                "type": "string",
                "description": (
                    "Required only when status is 'contested': the exact "
                    "verbatim substring of the cited span that contradicts "
                    "the claim."
                ),
            },
        },
        "required": ["status"],
    },
}


class VerifierRuling(BaseModel):
    """A verifier's judgment on one claim, against its own cited span."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["confirmed", "contested", "unverifiable"]
    source_span: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _contested_requires_its_own_span(self) -> "VerifierRuling":
        if self.status == "contested" and not self.source_span:
            raise ValueError("a contested ruling must supply its own source_span")
        return self


class InvalidRulingError(Exception):
    """Raised when a verifier's structured output cannot be trusted.

    Covers Pydantic validation failure, a missing tool call, and a
    contested ruling whose source_span is not a verbatim substring of the
    span the verifier was actually given. Callers should catch this
    specifically, log it, and drop the ruling rather than retry or repair.
    """


def _client() -> Anthropic:
    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set; add it to .env")
    return Anthropic(api_key=api_key)


def _cache_path(claim_id: str, cache_dir: Path) -> Path:
    return cache_dir / f"{claim_id}.verifier.json"


def _write_cache(claim_id: str, raw: dict, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = {"claim_id": claim_id, "model": VERIFIER_MODEL, "ruling": raw}
    _cache_path(claim_id, cache_dir).write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def _tool_input(response, tool_name: str) -> dict | None:
    for block in response.content:
        if getattr(block, "type", None) == "tool_use" and block.name == tool_name:
            return block.input
    return None


def _parse_ruling(
    raw: dict | None,
    *,
    error_context: str,
    quotable_span: str,
    cache_key: str,
    cache_dir: Path,
) -> VerifierRuling:
    if raw is None:
        raise InvalidRulingError(f"no record_ruling tool call {error_context}")

    _write_cache(cache_key, raw, cache_dir)

    try:
        ruling = VerifierRuling(**raw)
    except ValidationError as exc:
        raise InvalidRulingError(f"malformed ruling {error_context}: {exc}") from exc

    if ruling.status == "contested" and ruling.source_span not in quotable_span:
        raise InvalidRulingError(
            f"contested ruling {error_context} cites text not present in "
            f"the span it was entitled to quote: {ruling.source_span!r}"
        )

    return ruling


def verify(
    claim: Claim,
    *,
    client: Anthropic | None = None,
    cache_dir: Path = OFFLINE_DIR,
) -> VerifierRuling:
    """Judge one claim against its own cited span.

    Raises `InvalidRulingError` if the model's output cannot be trusted --
    callers are expected to catch it, log to stderr, and drop the ruling.
    """
    client = client or _client()

    response = client.messages.create(
        model=VERIFIER_MODEL,
        max_tokens=1024,
        system=VERIFIER_SYSTEM_PROMPT,
        tools=[RECORD_RULING_TOOL],
        tool_choice={"type": "tool", "name": "record_ruling"},
        messages=[
            {
                "role": "user",
                "content": VERIFIER_USER_TEMPLATE.format(
                    subject=claim.subject_id,
                    predicate=claim.predicate,
                    object=claim.object,
                    source_span=claim.source_span,
                ),
            }
        ],
    )

    raw = _tool_input(response, "record_ruling")
    return _parse_ruling(
        raw,
        error_context=f"for claim {claim.id}",
        quotable_span=claim.source_span,
        cache_key=claim.id,
        cache_dir=cache_dir,
    )


def compare(
    claim: Claim,
    sibling: Claim,
    *,
    client: Anthropic | None = None,
    cache_dir: Path = OFFLINE_DIR,
) -> VerifierRuling:
    """Judge a new claim against one earlier claim about the same subject.

    Both claims' own cited spans are shown to the model. A contested
    ruling must quote verbatim from `claim`'s own span -- never the
    sibling's -- so the resulting claim's provenance always traces back to
    a document `claim` itself was drawn from.

    Raises `InvalidRulingError` if the model's output cannot be trusted --
    callers are expected to catch it, log to stderr, and drop the ruling.
    """
    client = client or _client()

    response = client.messages.create(
        model=VERIFIER_MODEL,
        max_tokens=1024,
        system=COMPARE_SYSTEM_PROMPT,
        tools=[RECORD_RULING_TOOL],
        tool_choice={"type": "tool", "name": "record_ruling"},
        messages=[
            {
                "role": "user",
                "content": COMPARE_USER_TEMPLATE.format(
                    new_subject=claim.subject_id,
                    new_predicate=claim.predicate,
                    new_object=claim.object,
                    new_source_span=claim.source_span,
                    existing_subject=sibling.subject_id,
                    existing_predicate=sibling.predicate,
                    existing_object=sibling.object,
                    existing_source_span=sibling.source_span,
                ),
            }
        ],
    )

    raw = _tool_input(response, "record_ruling")
    return _parse_ruling(
        raw,
        error_context=f"comparing claim {claim.id} to {sibling.id}",
        quotable_span=claim.source_span,
        cache_key=f"{claim.id}__vs__{sibling.id}",
        cache_dir=cache_dir,
    )


def _load_cached_raw(cache_key: str, cache_dir: Path) -> dict | None:
    path = _cache_path(cache_key, cache_dir)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("ruling")


def load_cached_ruling(claim: Claim, cache_dir: Path = OFFLINE_DIR) -> VerifierRuling:
    """Replay a previously cached verify() response instead of calling the API.

    Used by `cm.verify --offline`. Raises FileNotFoundError if no cached
    ruling exists for this claim.
    """
    cache_key = claim.id
    raw = _load_cached_raw(cache_key, cache_dir)
    if raw is None:
        raise FileNotFoundError(
            f"no cached verifier ruling for claim {claim.id} at "
            f"{_cache_path(cache_key, cache_dir)}"
        )
    return _parse_ruling(
        raw,
        error_context=f"(cached) for claim {claim.id}",
        quotable_span=claim.source_span,
        cache_key=cache_key,
        cache_dir=cache_dir,
    )


def load_cached_comparison(
    claim: Claim, sibling: Claim, cache_dir: Path = OFFLINE_DIR
) -> VerifierRuling:
    """Replay a previously cached compare() response instead of calling the API.

    Used by `cm.verify --offline`. Raises FileNotFoundError if no cached
    comparison exists for this claim/sibling pair.
    """
    cache_key = f"{claim.id}__vs__{sibling.id}"
    raw = _load_cached_raw(cache_key, cache_dir)
    if raw is None:
        raise FileNotFoundError(
            f"no cached comparison for {cache_key} at {_cache_path(cache_key, cache_dir)}"
        )
    return _parse_ruling(
        raw,
        error_context=f"(cached) comparing claim {claim.id} to {sibling.id}",
        quotable_span=claim.source_span,
        cache_key=cache_key,
        cache_dir=cache_dir,
    )
