"""API tests - run without real OpenAI API calls (mocked via conftest)."""
import pytest
from fastapi.testclient import TestClient

# Import after conftest sets env; app uses lazy init so no API calls at import
from app import app

client = TestClient(app)


def test_search_endpoint():
    response = client.post("/search", json={"query": "vegan cafe Bondi"})
    assert response.status_code == 200
    data = response.json()

    assert "answer" in data
    assert "top_results" in data
    assert "follow_up" in data
    assert isinstance(data["top_results"], list)
    assert len(data["top_results"]) <= 3
    assert "Would you like directions" in data["follow_up"] or "book a table" in data["follow_up"].lower()


def test_search_response_shape():
    response = client.post("/search", json={"query": "coffee Sydney"})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "top_results" in data
    assert "follow_up" in data


def test_search_empty_query():
    """Empty query should still return 200 (validation allows empty string)."""
    response = client.post("/search", json={"query": ""})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "top_results" in data
