import os
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Depends,
    Header,
    HTTPException,
    status
)
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models

from chunking import (
    extract_document,
    fixed_size_chunking,
    create_metadata,
    generate_chunk_id
)


# CONFIGURATION

COLLECTION_NAME = "document_chunks"
DOCUMENT_DIR = Path("documents")
QDRANT_PATH = "./qdrant_data"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

API_KEY = os.getenv("API_KEY")
if not API_KEY:
    raise ValueError("API_KEY missing in .env file")


# REQUEST AND RESPONSE MODELS

class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_type: Optional[str] = None
    min_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0
    )


class SearchResult(BaseModel):
    source: str
    page: int
    section: str
    score: float
    text: str


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


# API KEY AUTHENTICATION

def verify_api_key(
    x_api_key: str = Header(default=None)
):
    if x_api_key != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key"
        )


# APPLICATION STARTUP

@asynccontextmanager
async def lifespan(app: FastAPI):

    DOCUMENT_DIR.mkdir(exist_ok=True)

    print("Loading embedding model...")

    app.state.model = SentenceTransformer(MODEL_NAME)

    print("Connecting to Qdrant...")

    app.state.client = QdrantClient(path=QDRANT_PATH)

    if not app.state.client.collection_exists(COLLECTION_NAME):

        app.state.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=384,
                distance=models.Distance.COSINE
            )
        )

    yield

    app.state.client.close()


app = FastAPI(
    title="Document Search API",
    description="Search documents using embeddings and Qdrant",
    version="1.0.0",
    lifespan=lifespan
)


# GET /health

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "Document Search API"
    }


# POST /search

@app.post(
    "/search",
    response_model=SearchResponse,
    dependencies=[Depends(verify_api_key)]
)
def search_documents(request: SearchRequest):

    model = app.state.model
    client = app.state.client

    query_vector = model.encode(
        request.query,
        normalize_embeddings=True
    ).tolist()

    conditions = []

    if request.doc_type:
        conditions.append(
            models.FieldCondition(
                key="doc_type",
                match=models.MatchValue(
                    value=request.doc_type.lower()
                )
            )
        )

    query_filter = None

    if conditions:
        query_filter = models.Filter(must=conditions)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=request.top_k,
        with_payload=True
    ).points

    output = []

    for result in results:

        payload = result.payload or {}
        score = float(result.score)

        if (
            request.min_score is not None
            and score < request.min_score
        ):
            continue

        output.append(
            SearchResult(
                source=payload.get("source", "Unknown"),
                page=int(payload.get("page", 1)),
                section=payload.get(
                    "section_heading",
                    "General"
                ),
                score=round(score, 4),
                text=payload.get("text", "")
            )
        )

    return SearchResponse(
        query=request.query,
        results=output
    )


# POST /documents

@app.post(
    "/documents",
    dependencies=[Depends(verify_api_key)]
)
async def upload_document(
    file: UploadFile = File(...)
):

    allowed_extensions = {
        ".pdf",
        ".docx",
        ".txt"
    }

    filename = Path(file.filename or "").name
    extension = Path(filename).suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, DOCX and TXT files are supported"
        )

    if not filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required"
        )

    file_path = DOCUMENT_DIR / filename

    with file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        pages = extract_document(file_path)

        if not pages:
            raise ValueError("No readable text found in document")

        all_texts = []
        all_metadata = []
        all_ids = []

        for page_data in pages:

            page_text = page_data["text"]
            page_number = page_data["page"]

            chunks = fixed_size_chunking(
                page_text,
                chunk_size=512,
                overlap=50
            )

            for chunk_index, content in enumerate(chunks):

                metadata = create_metadata(
                    source=filename,
                    page=page_number,
                    content=content,
                    chunk_index=chunk_index
                )

                chunk_id = generate_chunk_id(
                    filename,
                    page_number,
                    content
                )

                all_texts.append(content)
                all_metadata.append(metadata)
                all_ids.append(chunk_id)

        if not all_texts:
            raise ValueError("Document did not produce any chunks")

        model = app.state.model
        client = app.state.client

        embeddings = model.encode(
            all_texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        points = []

        for chunk_id, content, metadata, embedding in zip(
            all_ids,
            all_texts,
            all_metadata,
            embeddings
        ):

            import uuid

            point_uuid = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    chunk_id
                )
            )

            points.append(
                models.PointStruct(
                    id=point_uuid,
                    vector=embedding.tolist(),
                    payload={
                        "text": content,
                        **metadata
                    }
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        return {
            "message": "Document uploaded and indexed successfully",
            "source": filename,
            "chunks_indexed": len(points)
        }

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=f"Document processing failed: {str(error)}"
        )



if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "api:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
