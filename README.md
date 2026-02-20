# Business Lookup Assistant

A lightweight LLM-powered microservice that:
- Accepts natural language queries (e.g., "Find vegan cafes near Bondi")
- Performs semantic search over a mock business dataset using OpenAI embeddings
- Returns the top 3 most relevant businesses
- Generates a natural-language summary using an LLM
- Adds a follow-up question ("Would you like directions or to book a table?")

## Tech Stack
- FastAPI (ASGI)
- OpenAI `text-embedding-3-small`
- LangChain + Chroma (in-memory vector store)
- OpenAI `gpt-4o-mini`

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set your OpenAI API key (required for running the server):
   ```bash
   # Linux / macOS / Git Bash
   export OPENAI_API_KEY="your_api_key_here"

   # Windows (CMD)
   set OPENAI_API_KEY=your_api_key_here

   # Windows (PowerShell)
   $env:OPENAI_API_KEY="your_api_key_here"
   ```

   Or copy `.env.example` to `.env` and add your key:
   ```bash
   cp .env.example .env
   # Edit .env and set OPENAI_API_KEY=sk-...
   ```

## Run Locally

```bash
uvicorn app:app --reload
```

Or with Make:
```bash
make run
```

API docs: http://127.0.0.1:8000/docs

## Run Tests

Tests use mocks and **do not require** a real OpenAI API key:

```bash
pytest -v
```

Or: `make test`

## Docker

Build:
```bash
make docker-build
# or: docker build -t business-lookup .
```

Run (pass your API key via environment):
```bash
# Linux / macOS / Git Bash
export OPENAI_API_KEY="your_api_key_here"
make docker-run

# Or directly:
docker run -p 8000:8000 -e OPENAI_API_KEY=your_api_key_here business-lookup
```

## API

**POST** `/search`

Request body:
```json
{"query": "Find vegan cafes near Bondi"}
```

Response:
```json
{
  "answer": "Natural language summary...",
  "top_results": [{"name": "...", "category": "...", "location": "...", "description": "..."}],
  "follow_up": "Would you like directions or to book a table?"
}
```
