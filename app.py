"""
Business Lookup Assistant - LLM-powered semantic search over business data.
Uses lazy initialization so the app can be imported without API calls (e.g. in tests).
"""
import json
import os
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage

# Load environment variables
load_dotenv()

# ---------- Lazy singletons (only created on first request) ----------

_vector_store = None
_llm = None


def _require_api_key() -> None:
    """Raise if OPENAI_API_KEY is missing or looks like a test placeholder."""
    key = os.getenv("OPENAI_API_KEY")
    if not key or key.strip() == "":
        raise RuntimeError("OPENAI_API_KEY is not set in environment variables.")
    if key.startswith("sk-test-") or key == "sk-test-placeholder":
        raise RuntimeError(
            "OPENAI_API_KEY must be a real OpenAI API key. "
            "Use a real key for production; tests use mocks and do not need one."
        )


def get_vector_store():
    """Lazily build and return the in-memory vector store. Requires OPENAI_API_KEY on first call."""
    global _vector_store
    if _vector_store is None:
        _require_api_key()
        from langchain_openai import OpenAIEmbeddings
        from langchain_community.vectorstores import Chroma

        businesses = load_businesses(DATA_PATH)
        docs = [
            Document(
                page_content=f"{b['name']}, {b['category']} in {b['location']}. {b['description']}",
                metadata=b,
            )
            for b in businesses
        ]
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        _vector_store = Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            persist_directory=None,
        )
    return _vector_store


def get_llm():
    """Lazily create and return the LLM. Requires OPENAI_API_KEY on first call."""
    global _llm
    if _llm is None:
        _require_api_key()
        from langchain_openai import ChatOpenAI

        _llm = ChatOpenAI(model="gpt-4o-mini")
    return _llm


# ---------- Data loading ----------

DATA_PATH = Path(__file__).resolve().parent / "data" / "businesses.json"


def load_businesses(path: Path) -> List[dict]:
    if not path.exists():
        return [
            {
                "name": "Mock Shop",
                "category": "Cafe",
                "location": "Bondi",
                "description": "Great coffee",
            }
        ]
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# ---------- Retrieval ----------


def retrieve_top_k(vector_store, query: str, k: int = 3) -> List[Document]:
    return vector_store.similarity_search(query, k=k)


# ---------- LLM ----------


def generate_answer(query: str, docs: List[Document]) -> str:
    if not docs:
        return "I couldn't find any matching businesses."

    context = "\n".join(
        [
            f"- {d.metadata['name']} ({d.metadata['category']}, {d.metadata['location']}): {d.metadata['description']}"
            for d in docs
        ]
    )

    messages = [
        SystemMessage(
            content="You are a concise business assistant. Use the provided context only."
        ),
        HumanMessage(content=f"Query: {query}\n\nContext:\n{context}"),
    ]

    llm = get_llm()
    response = llm.invoke(messages)
    return response.content


def generate_follow_up(docs: List[Document]) -> str:
    if not docs:
        return "Try another search?"
    return "Would you like directions or to book a table?"


# ---------- FastAPI Models ----------


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str
    top_results: List[dict]
    follow_up: Optional[str] = None


# ---------- FastAPI App ----------


app = FastAPI(title="Business Lookup Assistant")


@app.post("/search", response_model=QueryResponse)
def search_businesses(req: QueryRequest):
    vector_store = get_vector_store()
    docs = retrieve_top_k(vector_store, req.query, k=3)
    answer = generate_answer(req.query, docs)
    follow_up = generate_follow_up(docs)

    return QueryResponse(
        answer=answer,
        top_results=[d.metadata for d in docs],
        follow_up=follow_up,
    )
