import time
import numpy as np
import faiss


NUM_VECTORS = 50_000
DIMENSION = 384
NUM_QUERIES = 200
TOP_K = 10

np.random.seed(42)


# 1. GENERATE RANDOM VECTORS

print("Generating random vectors...")

vectors = np.random.random(
    (NUM_VECTORS, DIMENSION)
).astype("float32")

queries = np.random.random(
    (NUM_QUERIES, DIMENSION)
).astype("float32")


# Normalize vectors for cosine similarity.
faiss.normalize_L2(vectors)
faiss.normalize_L2(queries)


# 2. EXACT SEARCH

print("\nBuilding exact FAISS index...")

exact_index = faiss.IndexFlatIP(DIMENSION)

exact_index.add(vectors)

start_time = time.perf_counter()

exact_distances, exact_indices = exact_index.search(
    queries,
    TOP_K
)

exact_time = time.perf_counter() - start_time


# 3. HNSW APPROXIMATE SEARCH

print("Building HNSW index...")

hnsw_index = faiss.IndexHNSWFlat(
    DIMENSION,
    32,
    faiss.METRIC_INNER_PRODUCT
)

hnsw_index.hnsw.efConstruction = 100
hnsw_index.hnsw.efSearch = 64

hnsw_index.add(vectors)

start_time = time.perf_counter()

hnsw_distances, hnsw_indices = hnsw_index.search(
    queries,
    TOP_K
)

hnsw_time = time.perf_counter() - start_time


# 4. CALCULATE RECALL@10

recall_values = []

for exact_result, hnsw_result in zip(
    exact_indices,
    hnsw_indices
):

    exact_set = set(exact_result)
    hnsw_set = set(hnsw_result)

    recall = len(exact_set.intersection(hnsw_set)) / TOP_K

    recall_values.append(recall)


recall_at_10 = np.mean(recall_values)


# 5. DISPLAY RESULTS

exact_ms = exact_time * 1000
hnsw_ms = hnsw_time * 1000

print("\n========== FAISS RESULTS ==========")

print(f"Number of vectors : {NUM_VECTORS}")
print(f"Vector dimension  : {DIMENSION}")
print(f"Number of queries : {NUM_QUERIES}")
print(f"Top K             : {TOP_K}")

print("\nExact Search")
print(f"Time: {exact_ms:.2f} ms")

print("\nHNSW Search")
print(f"Time: {hnsw_ms:.2f} ms")

print(f"\nRecall@10: {recall_at_10:.4f}")

if hnsw_time > 0:
    print(
        f"\nSpeedup: {exact_time / hnsw_time:.2f}x"
    )

