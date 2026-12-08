import pytest
from pydantic import ValidationError

from app.agents.claim_classifier import ClaimClassification
from app.agents.verification import VerdictResponse
from app.schemas.verification import ClaimResult, Verdict, VerificationSummary


VERDICTS = {
    "strongly_supported",
    "supported",
    "mixed",
    "weak",
    "contradicted",
    "outdated",
    "not_verifiable",
}

VALID_VERDICT = {
    "verdict": "supported",
    "confidence": 0.85,
    "reasoning": "Multiple sources confirm this claim with high reliability.",
    "supporting_sources": ["https://example.com/source1"],
    "contradicting_sources": [],
}


def test_claim_classification_accepts_valid_input():
    payload = {
        "claim_id": "clm_123",
        "is_verifiable": True,
        "reason": "Contains specific numbers",
    }
    assert ClaimClassification(**payload).model_dump() == payload


def test_claim_classification_requires_reason():
    with pytest.raises(ValidationError) as error:
        ClaimClassification(claim_id="clm_123", is_verifiable=True)
    assert error.value.errors()[0]["loc"] == ("reason",)


def test_verdict_response_accepts_valid_input():
    assert VerdictResponse(**VALID_VERDICT).model_dump() == VALID_VERDICT


@pytest.mark.parametrize(
    ("field", "value", "error_type"),
    [
        ("verdict", "invalid_verdict", "literal_error"),
        ("confidence", 1.5, "less_than_equal"),
        ("confidence", -0.1, "greater_than_equal"),
        ("reasoning", "Short", "string_too_short"),
    ],
)
def test_verdict_response_rejects_invalid_input(field, value, error_type):
    with pytest.raises(ValidationError) as error:
        VerdictResponse(**(VALID_VERDICT | {field: value}))
    assert error.value.errors()[0]["loc"] == (field,)
    assert error.value.errors()[0]["type"] == error_type


def test_api_verdicts_match_summary_fields():
    assert {verdict.value for verdict in Verdict} == VERDICTS
    assert set(VerificationSummary.model_fields) == VERDICTS


@pytest.mark.parametrize("verdict", sorted(VERDICTS) + ["invalid_verdict"])
def test_api_claim_result_validates_verdict(verdict):
    payload = {
        "id": "clm_123",
        "span": [0, 10],
        "text": "Test claim",
        "verdict": verdict,
        "confidence": VALID_VERDICT["confidence"],
        "reasoning": VALID_VERDICT["reasoning"],
        "sources": {},
    }
    if verdict == "invalid_verdict":
        with pytest.raises(ValidationError) as error:
            ClaimResult(**payload)
        assert error.value.errors()[0]["loc"] == ("verdict",)
    else:
        assert ClaimResult(**payload).model_dump(mode="json")["verdict"] == verdict
        assert VerdictResponse(**(VALID_VERDICT | {"verdict": verdict})).verdict == verdict
