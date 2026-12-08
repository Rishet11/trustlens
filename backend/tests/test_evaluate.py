import json
from types import SimpleNamespace

import pytest

import evaluate
from app.agents import pipeline
from app.schemas.verification import Verdict


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("returned_text", "expected_prediction", "accuracy"),
    [
        ("Mars is the closest planet to the Sun.", "no_prediction", "0.0% (0/1)"),
        (" Venus is the closest planet\nto the Sun. ", "contradicted", "100.0% (1/1)"),
    ],
)
async def test_evaluator_requires_matching_claim_text(
    tmp_path, monkeypatch, capsys, returned_text, expected_prediction, accuracy
):
    input_text = "Venus is the closest  planet to the Sun."
    verdict = Verdict.CONTRADICTED
    dataset = tmp_path / "evaluation"
    dataset.mkdir()
    (dataset / "claims.jsonl").write_text(
        json.dumps({"text": input_text, "expected_verdict": verdict.value}) + "\n",
        encoding="utf-8",
    )

    async def run(text):
        assert text == input_text
        return {"claims": [SimpleNamespace(text=returned_text, verdict=verdict)]}

    monkeypatch.setenv("GROQ_API_KEY", "offline-test-key")
    monkeypatch.setattr(evaluate, "__file__", tmp_path / "evaluate.py")
    stub_pipeline = SimpleNamespace(run=run)
    monkeypatch.setattr(pipeline, "VerificationPipeline", lambda: stub_pipeline)

    await evaluate.main()

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"Accuracy: {accuracy}"
    columns = lines[2].split("\t")[1:]
    verdict_row = next(
        line for line in lines[3:] if line.startswith(f"{verdict.value}\t")
    )
    counts = verdict_row.split("\t")[1:]
    assert dict(zip(columns, counts))[expected_prediction] == "1"
