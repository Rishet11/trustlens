"""Run the live verification pipeline on the labelled claims."""

import asyncio
from collections import Counter
import json
import os
from pathlib import Path


async def main():
    if not os.environ.get("GROQ_API_KEY"):
        raise SystemExit("Set GROQ_API_KEY before running the live evaluation.")

    # Importing the pipeline initializes the database engine. Evaluation uses no database I/O.
    os.environ["DATABASE_URL"] = "sqlite:///:memory:"
    from app.agents.pipeline import VerificationPipeline
    from app.schemas.verification import Verdict

    dataset = Path(__file__).with_name("evaluation") / "claims.jsonl"
    with dataset.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows:
        raise SystemExit("The evaluation set is empty.")
    cases = [(row["text"], Verdict(row["expected_verdict"]).value) for row in rows]

    pipeline = VerificationPipeline()
    matrix = Counter()
    verdicts = [verdict.value for verdict in Verdict]
    no_prediction = "no_prediction"

    for text, expected in cases:
        result = await pipeline.run(text)
        claims = result["claims"]
        predicted = no_prediction
        if len(claims) == 1 and claims[0].text.split() == text.split():
            predicted = claims[0].verdict.value
        matrix[expected, predicted] += 1

    correct = sum(matrix[verdict, verdict] for verdict in verdicts)
    print(f"Accuracy: {correct / len(cases):.1%} ({correct}/{len(cases)})")
    print("Confusion matrix (rows: expected, columns: predicted)")
    predictions = verdicts + [no_prediction]
    print("\t".join(["expected/predicted", *predictions]))
    for expected in verdicts:
        counts = [str(matrix[expected, predicted]) for predicted in predictions]
        print("\t".join([expected, *counts]))


if __name__ == "__main__":
    asyncio.run(main())
