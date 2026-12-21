
import uuid

from sentence_transformers import SentenceTransformer

from qdrant_client import QdrantClient, models

from chunking import process_documents


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

COLLECTION_NAME = "document_chunks"
DB_PATH = "./qdrant_data"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------
# 1. INITIALIZE MODEL AND QDRANT
# --------------------------------------------------

print("Loading embedding model...")

model = SentenceTransformer(EMBEDDING_MODEL)

client = QdrantClient(path=DB_PATH)


# --------------------------------------------------
# 2. LOAD CHUNKS
# --------------------------------------------------

print("\nLoading document chunks...")

chunks = process_documents()

if not chunks:
    raise ValueError("No chunks found. Check your documents folder.")

print("Chunks loaded:", len(chunks))


# --------------------------------------------------
# 3. GENERATE EMBEDDINGS
# --------------------------------------------------

texts = [chunk["text"] for chunk in chunks]

print("\nGenerating embeddings...")

embeddings = model.encode(
    texts,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Embedding dimension:", embeddings.shape[1])


# --------------------------------------------------
# 4. CREATE QDRANT COLLECTION
# --------------------------------------------------

if client.collection_exists(COLLECTION_NAME):
    client.delete_collection(COLLECTION_NAME)

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=models.VectorParams(
        size=384,
        distance=models.Distance.COSINE
    ),
    # Start with HNSW disabled so its configuration
    # can be demonstrated before enabling it.
    hnsw_config=models.HnswConfigDiff(
        m=0
    )
)


# --------------------------------------------------
# 5. SHOW INDEX CONFIGURATION BEFORE HNSW
# --------------------------------------------------

info = client.get_collection(COLLECTION_NAME)

print("\n========== BEFORE HNSW ==========")
print("Collection:", COLLECTION_NAME)
print("Points:", info.points_count)
print("Indexed vectors:", info.indexed_vectors_count)
print("HNSW config:", info.config.hnsw_config)


# --------------------------------------------------
# 6. CREATE PAYLOAD INDEXES
# --------------------------------------------------

print("\nCreating payload indexes...")

client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="doc_type",
    field_schema=models.PayloadSchemaType.KEYWORD
)

client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="page",
    field_schema=models.PayloadSchemaType.INTEGER
)

client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="source",
    field_schema=models.PayloadSchemaType.KEYWORD
)


# --------------------------------------------------
# 7. PREPARE QDRANT POINTS
# --------------------------------------------------

points = []

for chunk, embedding in zip(chunks, embeddings):

    # Convert the SHA-256 chunk ID into a deterministic UUID.
    point_id = str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            chunk["id"]
        )
    )

    payload = {
        "text": chunk["text"],
        **chunk["metadata"]
    }

    points.append(
        models.PointStruct(
            id=point_id,
            vector=embedding.tolist(),
            payload=payload
        )
    )


# --------------------------------------------------
# 8. ENABLE HNSW INDEX
# --------------------------------------------------

print("\nEnabling HNSW index...")

client.update_collection(
    collection_name=COLLECTION_NAME,
    hnsw_config=models.HnswConfigDiff(
        m=16,
        ef_construct=100
    )
)

info = client.get_collection(COLLECTION_NAME)

print("\n========== AFTER HNSW ==========")
print("Collection:", COLLECTION_NAME)
print("HNSW config:", info.config.hnsw_config)
print("Indexed vectors:", info.indexed_vectors_count)


# --------------------------------------------------
# 9. INSERT CHUNKS
# --------------------------------------------------

print("\nInserting vectors into Qdrant...")

client.upsert(
    collection_name=COLLECTION_NAME,
    points=points,
    wait=True
)

initial_count = client.count(
    collection_name=COLLECTION_NAME,
    exact=True
).count

print("\nInitial vector count:", initial_count)


# --------------------------------------------------
# 10. FILTERED SEARCH: DOC_TYPE = PDF
# --------------------------------------------------

query = "What is blockchain technology?"

query_vector = model.encode(
    query,
    normalize_embeddings=True
).tolist()

pdf_filter = models.Filter(
    must=[
        models.FieldCondition(
            key="doc_type",
            match=models.MatchValue(value="pdf")
        )
    ]
)

pdf_results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=query_vector,
    query_filter=pdf_filter,
    limit=5,
    with_payload=True
).points

print("\n========== PDF FILTERED SEARCH ==========")

for result in pdf_results:

    print("\nSource:", result.payload["source"])
    print("Page:", result.payload["page"])
    print("Score:", round(result.score, 4))
    print("Snippet:", result.payload["text"][:200])


# --------------------------------------------------
# 11. FILTERED SEARCH: PAGE >= 3
# --------------------------------------------------

page_filter = models.Filter(
    must=[
        models.FieldCondition(
            key="page",
            range=models.Range(gte=3)
        )
    ]
)

page_results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=query_vector,
    query_filter=page_filter,
    limit=5,
    with_payload=True
).points

print("\n========== PAGE >= 3 SEARCH ==========")

for result in page_results:

    print("\nSource:", result.payload["source"])
    print("Page:", result.payload["page"])
    print("Score:", round(result.score, 4))
    print("Snippet:", result.payload["text"][:200])


# --------------------------------------------------
# 12. RE-UPSERT TEST
# --------------------------------------------------

print("\n========== RE-UPSERT TEST ==========")

client.upsert(
    collection_name=COLLECTION_NAME,
    points=points,
    wait=True
)

count_after_reupsert = client.count(
    collection_name=COLLECTION_NAME,
    exact=True
).count

print("Before re-upsert:", initial_count)
print("After re-upsert :", count_after_reupsert)

if initial_count == count_after_reupsert:
    print("PASS: Re-upsert did not increase vector count.")
else:
    print("FAIL: Vector count changed.")


# --------------------------------------------------
# 13. DELETE ONE SOURCE
# --------------------------------------------------

source_to_delete = chunks[0]["metadata"]["source"]

print("\n========== DELETE SOURCE ==========")
print("Deleting:", source_to_delete)

client.delete(
    collection_name=COLLECTION_NAME,
    points_selector=models.FilterSelector(
        filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(
                        value=source_to_delete
                    )
                )
            ]
        )
    ),
    wait=True
)

final_count = client.count(
    collection_name=COLLECTION_NAME,
    exact=True
).count

print("Count before deletion:", count_after_reupsert)
print("Count after deletion :", final_count)

print("\nDeleted source:", source_to_delete)
print("Remaining vectors:", final_count)

print("\nTask 3 Qdrant operations completed.")
