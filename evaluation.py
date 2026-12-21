
import uuid
import numpy as np

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models

from chunking import (
    DOCUMENT_DIR,
    extract_document,
    fixed_size_chunking,
    create_metadata,
    generate_chunk_id
)


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Replace page numbers with the actual pages in your documents.
EVALUATION_QUERIES = [
    {
        "query": "What is blockchain technology?",
        "source": "blockchain_basics.pdf",
        "page": 1
    },
    {
        "query": "How does blockchain maintain security?",
        "source": "blockchain_basics.pdf",
        "page": 2
    },
    {
        "query": "What is a distributed ledger?",
        "source": "blockchain_basics.pdf",
        "page": 1
    },
    {
        "query": "What are the applications of blockchain?",
        "source": "blockchain_applications.pdf",
        "page": 1
    },
    {
        "query": "How is blockchain used in finance?",
        "source": "blockchain_applications.pdf",
        "page": 2
    },
    {
        "query": "How does AI automation work?",
        "source": "ai_automation.pdf",
        "page": 1
    },
    {
        "query": "What are the benefits of AI automation?",
        "source": "ai_automation.pdf",
        "page": 2
    },
    {
        "query": "What tasks can AI automate?",
        "source": "ai_automation.pdf",
        "page": 1
    },
    {
        "query": "What happens inside a black hole?",
        "source": "black_holes.docx",
        "page": 1
    },
    {
        "query": "What is the event horizon?",
        "source": "black_holes.docx",
        "page": 1
    },
    {
        "query": "Why can light not escape a black hole?",
        "source": "black_holes.docx",
        "page": 1
    },
    {
        "query": "How does the time traveller travel through time?",
        "source": "time_travelling_story.txt",
        "page": 1
    },
    {
        "query": "What happens when the traveller reaches the past?",
        "source": "time_travelling_story.txt",
        "page": 1
    },
    {
        "query": "What problem does the time traveller face?",
        "source": "time_travelling_story.txt",
        "page": 1
    },
    {
        "query": "How does the time travel story end?",
        "source": "time_travelling_story.txt",
        "page": 1
    }
]


def build_collection(client, model, chunk_size, collection_name):

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=384,
            distance=models.Distance.COSINE
        )
    )

    points = []

    files = sorted(
        path for path in DOCUMENT_DIR.iterdir()
        if path.suffix.lower() in [".pdf", ".docx", ".txt"]
    )

    for file_path in files:

        pages = extract_document(file_path)

        for page_data in pages:

            chunks = fixed_size_chunking(
                page_data["text"],
                chunk_size=chunk_size,
                overlap=min(50, chunk_size - 1)
            )

            for index, content in enumerate(chunks):

                metadata = create_metadata(
                    file_path.name,
                    page_data["page"],
                    content,
                    index
                )

                chunk_id = generate_chunk_id(
                    file_path.name,
                    page_data["page"],
                    content
                )

                point_id = str(
                    uuid.uuid5(uuid.NAMESPACE_URL, chunk_id)
                )

                points.append({
                    "id": point_id,
                    "text": content,
                    "metadata": metadata
                })

    texts = [point["text"] for point in points]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    qdrant_points = []

    for point, embedding in zip(points, embeddings):

        qdrant_points.append(
            models.PointStruct(
                id=point["id"],
                vector=embedding.tolist(),
                payload={
                    "text": point["text"],
                    **point["metadata"]
                }
            )
        )

    client.upsert(
        collection_name=collection_name,
        points=qdrant_points,
        wait=True
    )

    return len(points)


def evaluate_collection(client, model, collection_name):

    hit1 = 0
    hit3 = 0
    hit5 = 0
    reciprocal_ranks = []

    for item in EVALUATION_QUERIES:

        query_vector = model.encode(
            item["query"],
            normalize_embeddings=True
        ).tolist()

        results = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=5,
            with_payload=True
        ).points

        expected_source = item["source"]
        expected_page = item["page"]

        matching_ranks = []

        for rank, result in enumerate(results, start=1):

            payload = result.payload or {}

            if (
                payload.get("source") == expected_source
                and int(payload.get("page", -1)) == expected_page
            ):
                matching_ranks.append(rank)

        if matching_ranks:
            best_rank = min(matching_ranks)
            reciprocal_ranks.append(1 / best_rank)

            if best_rank <= 1:
                hit1 += 1

            if best_rank <= 3:
                hit3 += 1

            if best_rank <= 5:
                hit5 += 1

        else:
            reciprocal_ranks.append(0)

    total = len(EVALUATION_QUERIES)

    return {
        "Hit@1": hit1 / total,
        "Hit@3": hit3 / total,
        "Hit@5": hit5 / total,
        "MRR": sum(reciprocal_ranks) / total
    }


def main():

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    results = {}

    for chunk_size in [256, 512]:

        print(f"\nEvaluating chunk size: {chunk_size}")

        # Separate in-memory database for each configuration.
        client = QdrantClient(":memory:")

        collection_name = f"evaluation_{chunk_size}"

        total_chunks = build_collection(
            client,
            model,
            chunk_size,
            collection_name
        )

        metrics = evaluate_collection(
            client,
            model,
            collection_name
        )

        results[chunk_size] = metrics

        print("Chunks:", total_chunks)

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

        client.close()

    print("\n========== CONFIGURATION COMPARISON ==========")

    print(
        f"{'Chunk size':<15}"
        f"{'Hit@1':<12}"
        f"{'Hit@3':<12}"
        f"{'Hit@5':<12}"
        f"{'MRR':<12}"
    )

    for size, metrics in results.items():

        print(
            f"{size:<15}"
            f"{metrics['Hit@1']:<12.4f}"
            f"{metrics['Hit@3']:<12.4f}"
            f"{metrics['Hit@5']:<12.4f}"
            f"{metrics['MRR']:<12.4f}"
        )

    best_size = max(
        results,
        key=lambda size: (
            results[size]["MRR"],
            results[size]["Hit@5"]
        )
    )

    print(f"\nBetter configuration based on MRR: {best_size}")


if __name__ == "__main__":
    main()
