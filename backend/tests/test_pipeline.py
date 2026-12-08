import json
import re

import httpx
import pytest

from app.agents.pipeline import VerificationPipeline
from app.core.config import settings
from app.schemas.verification import ClaimResult, SourceRole, Verdict


@pytest.mark.asyncio
async def test_pipeline_passes_claim_and_evidence_through_every_node(monkeypatch):
    claim_text = "Apollo 11 landed on the Moon in 1969."
    opinion = "The Moon is prettier than Mars."
    text = f"{claim_text} {opinion}"
    query = "Apollo 11 lunar landing date"
    source_url = "https://www.nasa.gov/missions/apollo/apollo-11-mission-overview/"
    source_snippet = "Apollo 11 landed on July 20, 1969."
    other_url = "https://example.com/moon"
    reasoning = "The NASA mission record confirms the landing date."
    calls = []

    def handle_request(request):
        if request.url.host == "html.duckduckgo.com":
            calls.append("retrieval")
            assert request.method == "GET"
            assert request.url.params["q"] == query
            return httpx.Response(
                200,
                text=f"""
                    <div class="result">
                        <a class="result__a" href="{other_url}">Moon overview</a>
                        <p class="result__snippet">The Moon orbits Earth.</p>
                    </div>
                    <div class="result">
                        <a class="result__a" href="{source_url}">Apollo 11 mission</a>
                        <p class="result__snippet">{source_snippet}</p>
                    </div>
                """,
            )

        assert request.method == "POST"
        assert request.url == "https://api.groq.com/openai/v1/chat/completions"
        prompt = json.loads(request.content)["messages"][-1]["content"]

        if prompt.startswith("You are an expert at identifying factual claims"):
            calls.append("extraction")
            assert f"TEXT TO ANALYZE:\n{text}\n" in prompt
            # The decomposer converts one-based model offsets to Python indices.
            content = json.dumps(
                {
                    "claims": [
                        {
                            "text": claim_text,
                            "span_start": 1,
                            "span_end": len(claim_text) + 1,
                            "claim_type": "temporal",
                            "time_sensitivity": "low",
                        },
                        {
                            "text": opinion,
                            "span_start": len(claim_text) + 2,
                            "span_end": len(text) + 1,
                        },
                    ]
                }
            )
        elif prompt.startswith("Analyze these claims"):
            calls.append("classification")
            claims = re.findall(r"^- ID: (clm_[a-f0-9]+), Text: (.+)$", prompt, re.MULTILINE)
            assert [claim for _, claim in claims] == [claim_text, opinion]
            content = json.dumps(
                [
                    {"claim_id": claims[0][0], "is_verifiable": True, "reason": "Specific date"},
                    {"claim_id": claims[1][0], "is_verifiable": False, "reason": "Opinion"},
                ]
            )
        elif prompt.startswith("Generate effective search queries"):
            calls.append("planning")
            assert f"Claim: {claim_text}" in prompt
            assert opinion not in prompt
            content = json.dumps([query])
        elif prompt.startswith("Rate how relevant this evidence"):
            assert f"Claim: {claim_text}" in prompt
            if source_snippet in prompt:
                calls.append("ranking NASA result")
                content = "1.0"
            else:
                calls.append("ranking other result")
                assert "The Moon orbits Earth." in prompt
                content = "0.1"
        else:
            calls.append("verification")
            assert prompt.startswith("You are an expert fact-checker")
            assert f"CLAIM TO VERIFY:\n{claim_text}" in prompt
            assert source_snippet in prompt
            assert prompt.index(source_url) < prompt.index(other_url)
            content = json.dumps(
                {
                    "verdict": "supported",
                    "confidence": 0.85,
                    "reasoning": reasoning,
                    "supporting_sources": [source_url],
                }
            )

        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    transport = httpx.MockTransport(handle_request)

    async def send_offline(self, request):
        return await transport.handle_async_request(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send_offline)
    monkeypatch.setattr(settings, "GROQ_API_KEY", "offline-test-key")
    monkeypatch.setattr(settings, "USE_FREE_SEARCH", True)

    result = await VerificationPipeline().run(f"\n<p>{claim_text}   {opinion}</p>\n")

    assert calls == [
        "extraction",
        "classification",
        "planning",
        "retrieval",
        "ranking other result",
        "ranking NASA result",
        "verification",
    ]
    assert result["models_used"] == [settings.LLM_MODEL]
    assert result["sources_checked"] == 2
    verified, = result["claims"]
    assert isinstance(verified, ClaimResult)
    assert verified.text == claim_text
    assert verified.span == [0, len(claim_text)]
    assert verified.verdict is Verdict.SUPPORTED
    assert verified.confidence == 0.85
    assert verified.reasoning == reasoning
    source, = verified.sources.supporting
    assert source.url == source_url
    assert source.snippet == source_snippet
    assert source.role is SourceRole.SUPPORTING
    assert verified.sources.contradicting == []
