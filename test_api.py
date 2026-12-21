
import numpy as np
import pytest

from contextlib import asynccontextmanager
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

import api


API_KEY = api.API_KEY


class FakeModel:

    def encode(
        self,
        texts,
        normalize_embeddings=True,
        show_progress_bar=False
    ):

        # Single query: return a 1D vector.
        if isinstance(texts, str):
            return np.ones(384, dtype="float32")

        # Multiple documents: return a 2D matrix.
        return np.ones(
            (len(texts), 384),
            dtype="float32"
        )


@pytest.fixture
def client(monkeypatch):

    @asynccontextmanager
    async def test_lifespan(application):

        application.state.model = FakeModel()

        application.state.client = QdrantClient(":memory:")

        application.state.client.create_collection(
            collection_name=api.COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=384,
                distance=models.Distance.COSINE
            )
        )

        application.state.client.upsert(
            collection_name=api.COLLECTION_NAME,
            points=[
                models.PointStruct(
                    id=1,
                    vector=[1.0] * 384,
                    payload={
                        "source": "blockchain_basics.pdf",
                        "page": 1,
                        "section_heading": "Introduction",
                        "doc_type": "pdf",
                        "text": "Blockchain is a distributed ledger."
                    }
                ),
                models.PointStruct(
                    id=2,
                    vector=[0.5] * 384,
                    payload={
                        "source": "black_holes.docx",
                        "page": 2,
                        "section_heading": "Event Horizon",
                        "doc_type": "docx",
                        "text": "An event horizon is a boundary."
                    }
                )
            ],
            wait=True
        )

        yield

        application.state.client.close()

    monkeypatch.setattr(
        api.app.router,
        "lifespan_context",
        test_lifespan
    )

    with TestClient(api.app) as test_client:
        yield test_client


def auth_headers():
    return {"X-API-Key": API_KEY}


# TEST 1: Health endpoint
def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


# TEST 2: API key is required
def test_missing_api_key(client):

    response = client.post(
        "/search",
        json={"query": "blockchain"}
    )

    assert response.status_code == 401


# TEST 3: top_k validation
def test_invalid_top_k(client):

    response = client.post(
        "/search",
        headers=auth_headers(),
        json={
            "query": "blockchain",
            "top_k": 25
        }
    )

    assert response.status_code == 422


# TEST 4: Search returns required fields
def test_search_results(client):

    response = client.post(
        "/search",
        headers=auth_headers(),
        json={
            "query": "blockchain",
            "top_k": 5
        }
    )

    assert response.status_code == 200

    results = response.json()["results"]

    assert len(results) > 0

    required_fields = {
        "source",
        "page",
        "section",
        "score",
        "text"
    }

    assert required_fields.issubset(results[0].keys())


# TEST 5: Document type filtering
def test_doc_type_filter(client):

    response = client.post(
        "/search",
        headers=auth_headers(),
        json={
            "query": "document",
            "top_k": 10,
            "doc_type": "pdf"
        }
    )

    assert response.status_code == 200

    for result in response.json()["results"]:
        assert result["source"].endswith(".pdf")


# TEST 6: Upload and index a document
def test_document_upload(client, monkeypatch):

    def fake_extract_document(file_path):
        return [
            {
                "page": 1,
                "text": (
                    "Blockchain is a distributed ledger. "
                    "It stores information in connected blocks."
                )
            }
        ]

    monkeypatch.setattr(
        api,
        "extract_document",
        fake_extract_document
    )

    response = client.post(
        "/documents",
        headers=auth_headers(),
        files={
            "file": (
                "test_document.txt",
                b"Sample document content",
                "text/plain"
            )
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["source"] == "test_document.txt"
    assert data["chunks_indexed"] > 0
