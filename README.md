# TrustLens

TrustLens extracts factual claims from text or web pages, searches for evidence, and assigns each claim a verdict. The React interface shows the verdict, confidence, reasoning, and sources when available. The repository also includes an unpacked Chrome Manifest V3 extension for submitting page text and highlighting claims.

## Verdicts

| API value | Meaning |
| --- | --- |
| `strongly_supported` | The model judges that the evidence strongly supports the claim. |
| `supported` | Evidence generally supports the claim. |
| `mixed` | Evidence conflicts or supports only part of the claim. |
| `weak` | The available support is limited or unreliable. |
| `contradicted` | Evidence contradicts the claim. |
| `outdated` | Evidence indicates that the claim is no longer current. |
| `not_verifiable` | There was too little evidence to verify the claim, or verification failed. |

The extraction and classification stages can filter out opinions and predictions before verification.

## How it works

FastAPI passes text to a LangGraph pipeline.

```text
Clean text → Extract claims → Filter claims → Plan queries
  → Retrieve evidence → Rank sources → Assign verdicts → Format results
```

The agents use Groq with Llama 3.3 and Llama 3.1. Retrieval defaults to DuckDuckGo. Source ranking uses relevance and domain reputation. Recency affects ranking when publication dates are available.

## Run locally

Use Python 3.11 and Node.js 22. Set `GROQ_API_KEY` in the backend shell. You can create a key in the [Groq console](https://console.groq.com/).

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
DATABASE_URL=sqlite:///./trustlens.db python -m uvicorn app.main:app --reload
```

The command uses SQLite for local startup. Start the frontend in a second shell.

```bash
cd frontend
npm ci
npm run dev
```

Open the app at [localhost:3000](http://localhost:3000) or the FastAPI docs at [127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### Chrome extension

1. Open `chrome://extensions/` and enable Developer mode.
2. Select **Load unpacked** and choose the repository's `extension/` folder.
3. With the backend running, open a web page and use the extension's page or selection verification command.

### API example

```bash
curl http://127.0.0.1:8000/v1/verify \
  -H 'Content-Type: application/json' \
  -d '{"text":"Apollo 11 landed on the Moon in 1969.","vertical":"general"}'
```

The response includes a `claims` list and a `summary` with a count for each verdict.

## Tests

From the repository root, with the backend environment active, run:

```bash
python -m pytest
```

The tests run the LangGraph nodes and stub Groq and web search at the HTTP boundary. They need no API key, network access, or running services.

## Live evaluation

The [labelled claim set](backend/evaluation/claims.jsonl) contains 18 public claims with references and three synthetic cases. Each case has a hand-assigned verdict and a label note. The pipeline retrieves its own evidence on each run.

From the repository root, with the backend environment active and `GROQ_API_KEY` set, run:

```bash
python backend/evaluate.py
```

The script sends each claim through the live pipeline and prints exact-match accuracy and a confusion matrix. It scores the verdict, including fallback verdicts, when the pipeline returns one claim whose text matches the input after whitespace normalization. Other results go in the `no_prediction` column and count as incorrect. Results depend on search and model responses at the time of the run.

## License

[MIT](LICENSE)
