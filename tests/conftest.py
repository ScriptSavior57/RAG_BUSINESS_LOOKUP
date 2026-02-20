"""
Pytest fixtures - mocks OpenAI/LangChain so tests never make real API calls.
"""

import sys
from pathlib import Path

# Add project root so "from app import app" works
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import pytest
from unittest.mock import patch, MagicMock

# Set placeholder key before app import so env check doesn't fail at import.
# Real key not needed: we mock get_vector_store and get_llm.
os.environ.setdefault("OPENAI_API_KEY", "sk-test-placeholder")


@pytest.fixture(autouse=True)
def mock_vector_store_and_llm():
    """Mock vector store and LLM so no real OpenAI calls are made."""
    from langchain_core.documents import Document

    mock_store = MagicMock()
    mock_docs = [
        Document(
            page_content="Green Earth Vegan, Cafe in Bondi. Plant-based cafe.",
            metadata={
                "name": "Green Earth Vegan",
                "category": "Cafe",
                "location": "Bondi",
                "description": "Plant-based cafe with smoothies and bowls.",
            },
        ),
        Document(
            page_content="Bondi Beach Espresso, Cafe in Bondi. Cozy coffee shop.",
            metadata={
                "name": "Bondi Beach Espresso",
                "category": "Cafe",
                "location": "Bondi",
                "description": "Cozy coffee shop with pastries and light brunch.",
            },
        ),
    ]
    mock_store.similarity_search.return_value = mock_docs

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(
        content="Green Earth Vegan and Bondi Beach Espresso are great options in Bondi."
    )

    with patch("app.get_vector_store", return_value=mock_store):
        with patch("app.get_llm", return_value=mock_llm):
            yield
