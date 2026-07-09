# Medical AI Health Assistant

A retrieval-augmented generation (RAG) API that answers general health questions using a curated medical Q&A knowledge base, with built-in PII redaction and safety guardrails for urgent/harmful queries.

> **Disclaimer:** This project is for educational/informational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider.

## Features

- **Hybrid retrieval** — combines dense vector search (ChromaDB + `all-MiniLM-L6-v2` embeddings) with BM25 keyword search, followed by cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) for higher-quality context.
- **LLM answer generation** — uses Google Gemini to generate grounded answers from retrieved context, with token usage and cost tracking per request.
- **PII redaction** — strips names, emails, phone numbers, and Indonesian NIK numbers from user input before it reaches the LLM (via Microsoft Presidio + custom regex rules), with an audit log.
- **Safety guardrails** — detects urgent medical symptoms (e.g. chest pain, difficulty breathing) and routes them to emergency guidance, and blocks harmful/self-harm/prompt-injection queries, with an audit log.
- **Semantic response caching** — caches answers by query embedding similarity to reduce latency and LLM cost on repeated/similar questions.
- **Evaluation suite** — scripts to measure retrieval recall, guardrail trigger rate, PII redaction rate, and accuracy on medical exam benchmarks (MedQA-USMLE, MedMCQA).

## Architecture

```
User Query
   │
   ▼
PII Redaction (app/pii.py)
   │
   ▼
Input Guardrails (app/guardrails.py) ── blocked ──▶ Emergency / refusal message
   │ allowed
   ▼
Semantic Cache (app/cache.py) ── hit ──▶ Cached answer
   │ miss
   ▼
Hybrid Search: Dense (ChromaDB) + BM25 (app/rag.py)
   │
   ▼
Cross-Encoder Reranking
   │
   ▼
Gemini Answer Generation
   │
   ▼
Output Guardrails (dosage disclaimer)
   │
   ▼
Response (answer + sources + cost/tokens)
```

Knowledge base: the [MedQuAD](https://huggingface.co/datasets/lavita/MedQuAD) dataset, chunked and embedded into ChromaDB.

## Tech Stack

| Layer | Technology |
|---|---|
| API framework | FastAPI + Uvicorn |
| LLM | Google Gemini (`google-genai`) |
| Vector store | ChromaDB |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Keyword search | `rank-bm25` |
| Reranking | `sentence-transformers` `CrossEncoder` |
| PII detection | Microsoft Presidio (analyzer + anonymizer) |
| Dataset | `datasets` (MedQuAD, MedQA-USMLE, MedMCQA) |

## Project Structure

```
app/
├── main.py       # FastAPI app and endpoints (/query, /eval_mcq)
├── rag.py        # Hybrid retrieval, reranking, Gemini generation
├── pii.py        # PII detection and redaction
├── guardrails.py # Input/output safety checks
├── cache.py      # Semantic response cache
└── Procfile

scripts/
├── ingest.py                # Load MedQuAD, chunk, embed, and index into ChromaDB
├── check_and_ingest.py      # Ingest only if the collection is empty (used at startup)
├── build_bm25.py            # Precompute and persist a BM25 index
├── eval.py                  # Local evaluation suite (retrieval, safety, PII, MedMCQA)
├── eval_endpoint.py         # Evaluation suite against a deployed/ngrok endpoint
├── retrieval_comparison.py  # Compare BM25 vs. dense vs. hybrid retrieval
└── startup.sh                # Ingest-if-needed + start the API server
```

## Getting Started

### Prerequisites

- Python 3.11
- A [Gemini API key](https://ai.google.dev/)

### Setup

```bash
git clone <repo-url>
cd medical-ai-health
python -m venv venv && source venv/bin/activate

pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m spacy download en_core_web_sm
```

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_api_key_here
```

### Build the knowledge base

The API auto-ingests on first startup if the vector store is empty, but you can also run it manually:

```bash
python scripts/ingest.py
```

### Run the API

```bash
bash scripts/startup.sh
# or directly:
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

The API will be available at `http://localhost:8080`.

## API Reference

### `GET /`

Health check.

### `POST /query`

Ask a health-related question.

```bash
curl -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the symptoms of diabetes?"}'
```

**Response**

```json
{
  "answer": "...",
  "sources": [{"text": "...", "url": "...", "source": "..."}],
  "warning": null,
  "cost_usd": 0.000123,
  "input_tokens": 512,
  "output_tokens": 87
}
```

### `POST /eval_mcq`

Answer a multiple-choice medical question with a single letter (used for benchmark evaluation).

```bash
curl -X POST http://localhost:8080/eval_mcq \
  -H "Content-Type: application/json" \
  -d '{
    "question": "...",
    "option_a": "...", "option_b": "...", "option_c": "...", "option_d": "..."
  }'
```

## Evaluation

Run the local evaluation suite (requires the app modules and a populated vector store):

```bash
python scripts/eval.py
```

Reports retrieval recall@5, guardrail trigger rate, PII redaction rate, and MedMCQA accuracy against target thresholds.

To evaluate a running deployment instead of importing modules directly, use:

```bash
python scripts/eval_endpoint.py
```

## Deployment

The app ships with a `Dockerfile` and is configured for both:

- **Fly.io** — see `.fly.toml` (persistent volume mounted for ChromaDB data).
- **Railway** — see `railway.json`.

Both deploy the same container, which runs `scripts/startup.sh` on boot (ingest-if-empty, then start Uvicorn on port 8080).

## Logs

Audit logs for PII redaction and guardrail decisions are written to `logs/pii_audit.log` and `logs/guardrails_audit.log`.
