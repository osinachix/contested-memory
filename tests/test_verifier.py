"""Tests for the pure-logic parts of cm.agents.verifier: ruling validation
and the contested-span verbatim check. No API calls.
"""

import pytest
from pydantic import ValidationError

from cm.agents.verifier import InvalidRulingError, VerifierRuling, _parse_ruling


def test_confirmed_ruling_does_not_require_source_span():
    ruling = VerifierRuling(status="confirmed")
    assert ruling.source_span is None


def test_contested_ruling_requires_source_span():
    with pytest.raises(ValidationError):
        VerifierRuling(status="contested")


def test_parse_ruling_rejects_missing_tool_call(tmp_path):
    with pytest.raises(InvalidRulingError):
        _parse_ruling(
            None,
            error_context="for claim x",
            quotable_span="some span",
            cache_key="x",
            cache_dir=tmp_path,
        )


def test_parse_ruling_rejects_contested_span_not_in_quotable_span(tmp_path):
    with pytest.raises(InvalidRulingError):
        _parse_ruling(
            {"status": "contested", "source_span": "invented text not in the span"},
            error_context="for claim x",
            quotable_span="the actual cited span text",
            cache_key="x",
            cache_dir=tmp_path,
        )


def test_parse_ruling_accepts_valid_contested_span(tmp_path):
    ruling = _parse_ruling(
        {"status": "contested", "source_span": "cited span"},
        error_context="for claim x",
        quotable_span="the actual cited span text",
        cache_key="x",
        cache_dir=tmp_path,
    )
    assert ruling.status == "contested"
    assert (tmp_path / "x.verifier.json").exists()
