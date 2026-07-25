"""Data model for the contested-memory graph.

Defines the two node types the rest of the system builds on: `Entity`, a named
thing claims can refer to, and `Claim`, a single (subject, predicate, object)
triple with mandatory provenance and a verification status. Takes nothing --
these are pure data models. Returns nothing -- instantiate them directly.

`Claim` is frozen: once constructed, a claim cannot be edited in place. A
correction is a new `Claim` with `contests_id` pointing at the one it disputes;
see the append-only policy in CLAUDE.md.
"""

from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

ClaimStatus = Literal["asserted", "confirmed", "contested", "unverifiable"]
ExtractedBy = Literal["extractor", "verifier"]


class Entity(BaseModel):
    """A named thing that claims can refer to as subject or object."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: uuid4().hex)
    label: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)


class Claim(BaseModel):
    """One (subject, predicate, object) triple with provenance and a status.

    Immutable once created. Every claim must cite the exact document and span
    it was drawn from -- a claim without a real, verbatim source span is
    invalid and must be rejected at construction time, not repaired.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(default_factory=lambda: uuid4().hex)

    subject_id: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    object: str = Field(min_length=1)

    source_doc: str = Field(min_length=1)
    source_span: str = Field(min_length=1)
    extracted_by: ExtractedBy
    extracted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    status: ClaimStatus = "asserted"
    contests_id: str | None = None
