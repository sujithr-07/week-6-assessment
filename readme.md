# Week 6 Assessment – Embeddings, Vector Databases and Semantic Search

## Project Overview

This project implements a document-based semantic search system using Python, text chunking, embeddings, vector databases and REST APIs.

The system processes documents related to Blockchain, AI Automation, Black Holes and Time Travelling Stories. It extracts text, divides documents into chunks, generates embeddings, stores vectors in Qdrant and provides semantic search through FastAPI.

## Technologies Used

- Python 3.11
- PyMuPDF – PDF text extraction
- python-docx – Word document extraction
- Tiktoken – Token-based chunking
- LangChain – Recursive character splitting
- Sentence Transformers – Text embeddings
- FAISS – Approximate nearest-neighbour experiment
- Qdrant – Vector storage and similarity search
- FastAPI – REST API development
- Pytest – API testing
- NumPy – Numerical operations

## Project Structure

```text
week-6-assessment/
│
├── documents/   
│
├── qdrant_data/
│
├── main.py
├── chunking.py
├── faiss_experiment.py
├── vector_store.py
├── api.py
├── evaluation.py
├── test_api.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Task 1 – Embeddings and Semantic Search

Implemented text embedding generation and semantic similarity search.

The Sentence Transformer model converts text into numerical vector representations.

Model used:

`sentence-transformers/all-MiniLM-L6-v2`

The model generates 384-dimensional embeddings.

Semantic search retrieves documents based on meaning rather than exact keyword matching.

## Task 2 – Chunking, Metadata and Stable IDs

### Document Extraction

The project supports three document formats:

- PDF using PyMuPDF.
- DOCX using python-docx.
- TXT using plain file reading.

At least five documents are processed.

### Chunking Methods

Three chunking techniques are implemented:

1. Fixed-size token chunking with overlap.
2. Sentence-based chunking.
3. RecursiveCharacterTextSplitter with chunk size 512 and overlap 50.

### Chunk Comparison

| Chunking Method  | Chunk Count |
| ---------------- | ----------: |
| Fixed 512/50     |          87 |
| Sentence-based   |          83 |
| Recursive 512/50 |         442 |

Actual counts depend on the input documents.

### Metadata

Every chunk stores:

- Source filename
- Page number
- Section heading
- Created date
- Chunk index
- Document type

### Stable IDs

SHA-256 hashing is used to generate deterministic chunk identifiers.

Identical source, page and chunk content produce identical IDs.

The `describe_chunk()` function generates citation information for each chunk.

## Task 3 – Vector Storage and ANN

### ANN and HNSW

Approximate Nearest Neighbour (ANN) finds similar vectors without comparing every vector in the dataset.

HNSW stands for Hierarchical Navigable Small World.

It organizes vectors into multiple graph layers.

Search moves through these layers to locate nearby vectors efficiently.

HNSW provides faster searches with a possible reduction in recall compared with exact search.

### FAISS Experiment

The FAISS experiment compares exact search and HNSW search.

| Parameter         |  Value |
| ----------------- | -----: |
| Number of vectors | 50,000 |
| Vector dimensions |    384 |
| Number of queries |    200 |
| Top K             |     10 |
| HNSW M            |     32 |
| efConstruction    |    100 |
| efSearch          |     64 |

Performance results are measured on the local machine.

| Search Method | Execution Time |
| ------------- | -------------- |
| Exact Search  | 151.87 ms      |
| HNSW Search   | 134.67 ms      |
| Recall@10     | 0.5220         |

### Qdrant Vector Storage

Qdrant is used to store document embeddings.

Configuration:

- Vector dimension: 384
- Distance metric: Cosine
- ANN index: HNSW
- Payload: Source, page, section heading, document type and chunk information.

### Filtering

The system supports metadata filtering.

Examples:

- Search only PDF documents.
- Search documents with page numbers greater than or equal to 3.

### Re-indexing and Deletion

The system tests re-upserting the same chunks without increasing the vector count.

It also supports deleting chunks belonging to a particular source using a payload filter.

### pgvector vs Qdrant

| Feature   | pgvector                         | Qdrant                            |
| --------- | -------------------------------- | --------------------------------- |
| Setup     | PostgreSQL extension             | Dedicated vector database         |
| Filtering | SQL                              | Payload filters                   |
| ANN       | HNSW and IVFFlat                 | HNSW                              |
| Scale     | Relational and vector workloads  | Vector search workloads           |
| Best use  | Existing PostgreSQL applications | Dedicated semantic search systems |

Qdrant was selected because of its convenient Python integration and metadata filtering capabilities.

## Task 4 – Search API and Evaluation

### FastAPI Endpoints

The project provides three API endpoints.

| Method | Endpoint       | Description                      |
| ------ | -------------- | -------------------------------- |
| GET    | `/health`    | Checks API health                |
| POST   | `/search`    | Searches indexed document chunks |
| POST   | `/documents` | Uploads and indexes documents    |

### Search Request

Example:

```json
{
  "query": "What is blockchain technology?",
  "top_k": 5,
  "doc_type": "pdf",
  "min_score": 0.3
}
```

The `top_k` parameter accepts values from 1 to 20.

### Search Response

Example:

```json
{
  "query": "What is blockchain technology?",
  "results": [
    {
      "source": "blockchain_basics.pdf",
      "page": 1,
      "section": "Introduction",
      "score": 0.89,
      "text": "Blockchain is a distributed ledger..."
    }
  ]
}
```

Response values are illustrative.

### API Key Authentication

Protected endpoints require an API key through the HTTP header:

`X-API-Key`

The API key is configured using the `API_KEY` environment variable.

### Evaluation Metrics

Fifteen evaluation queries are used to measure retrieval quality.

The following metrics are calculated:

- Hit@1
- Hit@3
- Hit@5
- Mean Reciprocal Rank (MRR)

Two chunk-size configurations are compared:

- Chunk size 256
- Chunk size 512

The configuration with the better measured MRR is selected.

### API Testing

Six pytest tests cover:

1. Health endpoint.
2. API key authentication.
3. Invalid top_k validation.
4. Search response fields.
5. Document type filtering.
6. Document upload and indexing.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/sujithr-07/week-6-assessment.git

cd week-6-assessment
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Key

PowerShell:

```powershell
$env:API_KEY="my-secret-key"
```

Replace the example with your own secret key.

## Running the Project

### Run Task 2 – Chunking

```bash
python chunking.py
```

### Run Task 3 – FAISS Experiment

```bash
python faiss_experiment.py
```

### Run Task 3 – Qdrant Vector Storage

```bash
python vector_store.py
```

### Run Task 4 – FastAPI Server

```bash
uvicorn api:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### Run Evaluation

```bash
python evaluation.py
```

### Run Tests

```bash
pytest -v
```

## Results

Fill in the following tables after running the experiments.

### Chunking Results

| Method           | Actual Chunks |
| ---------------- | ------------: |
| Fixed 512/50     |            87 |
| Sentence-based   |            83 |
| Recursive 512/50 |           442 |

### FAISS Performance

| Metric       | Actual Result |
| ------------ | ------------- |
| Exact Search | 151.87        |
| HNSW Search  | 134.67        |
| Recall@10    | 0.5220        |

### API Testing

Expected test coverage:

`6 pytest tests`

Record the actual test result after execution.

## Conclusion

This project demonstrates an end-to-end semantic document search pipeline.

It combines document extraction, multiple chunking methods, metadata management, deterministic chunk IDs, vector embeddings, approximate nearest-neighbour search and persistent vector storage.

FastAPI provides an interface for document uploads and semantic search, while evaluation metrics and automated tests help measure and validate the system.

The project demonstrates practical applications of embeddings, vector databases and Retrieval-Augmented Generation (RAG) infrastructure.
