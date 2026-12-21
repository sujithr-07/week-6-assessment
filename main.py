import os
import time
import numpy as np

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
from sklearn.cluster import KMeans
from collections import Counter

load_dotenv()

# 1. DATA: 10 SENTENCES

sentences = [
    "Machine learning helps computers learn from data.",
    "Artificial intelligence enables machines to think.",
    "Deep learning uses neural networks for prediction.",
    "AI models can recognize patterns in information.",

    "Python is a popular programming language.",
    "Python programming is widely used for software development.",

    "Cooking pasta requires boiling water.",
    "Preparing delicious meals requires fresh ingredients.",
    "Baking bread requires flour, yeast and water.",

    "Traveling to new countries is an exciting experience."
]

categories = [
    "AI", "AI", "AI", "AI",
    "Programming", "Programming",
    "Cooking", "Cooking", "Cooking",
    "Travel"
]

# 2. LOCAL EMBEDDINGS

print("\nLOCAL EMBEDDINGS ")

start = time.perf_counter()

local_model = SentenceTransformer("all-MiniLM-L6-v2")
local_embeddings = local_model.encode(
    sentences,
    convert_to_numpy=True
)

local_time = time.perf_counter() - start

print("Local embedding dimensions:", local_embeddings.shape)
print("Local embedding time:", round(local_time, 4), "seconds")

# 3. GEMINI API EMBEDDINGS

print("\n GEMINI EMBEDDINGS ")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY missing in .env file")

client = genai.Client(api_key=api_key)

start = time.perf_counter()

response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=sentences
)

gemini_embeddings = np.array([
    embedding.values
    for embedding in response.embeddings
])

gemini_time = time.perf_counter() - start

print("Gemini embedding dimensions:", gemini_embeddings.shape)
print("Gemini embedding time:", round(gemini_time, 4), "seconds")

print("\n TIME COMPARISON ")
print(f"Local model: {local_time:.4f} seconds")
print(f"Gemini API:  {gemini_time:.4f} seconds")

# 4. MANUAL COSINE SIMILARITY

def cosine_similarity(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)

    if a.shape != b.shape:
        raise ValueError("Vectors must have the same dimensions")

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        raise ValueError("Cosine similarity is undefined for zero vectors")

    return np.dot(a, b) / denominator


print("\nCOSINE SIMILARITY TESTS")

tests = [
    ([1, 2, 3], [2, 4, 6]),
    ([1, 0], [0, 1]),
    ([1, 0], [-1, 0])
]

for a, b in tests:
    manual = cosine_similarity(a, b)
    sklearn = sklearn_cosine([a], [b])[0][0]

    print(
        f"{a} vs {b} -> {manual:.1f} "
        f"| sklearn: {sklearn:.1f}"
    )

# 5. SIMILARITY MATRIX

print("\nSIMILARITY MATRIX ")

similarity_matrix = sklearn_cosine(local_embeddings)

np.set_printoptions(precision=3, suppress=True)
print(similarity_matrix)

# 6. THREE MOST SIMILAR PAIRS

print("\nTOP 3 SIMILAR PAIRS")

pairs = []

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        score = similarity_matrix[i][j]
        pairs.append((score, i, j))

pairs.sort(reverse=True)

for score, i, j in pairs[:3]:
    print(f"\nSimilarity: {score:.4f}")
    print("Sentence 1:", sentences[i])
    print("Sentence 2:", sentences[j])

# 7. NO COMMON WORDS BUT HIGH SEMANTIC SIMILARITY

print("\n SEMANTIC SIMILARITY EXAMPLE ")

s1 = "A puppy enjoys playing outdoors."
s2 = "A dog loves running outside."

e1 = local_model.encode([s1])[0]
e2 = local_model.encode([s2])[0]

score = cosine_similarity(e1, e2)

print("Sentence 1:", s1)
print("Sentence 2:", s2)
print("Cosine similarity:", round(score, 4))
print("These sentences have no common words but similar meanings.")

# --------------------------------------------------
# 8. USE CASE 1: SEMANTIC SEARCH
# --------------------------------------------------

print("\n SEMANTIC SEARCH ")

queries = [
    "How do computers learn?",
    "How can I prepare food?",
    "What language is used to build software?"
]

for query in queries:
    query_embedding = local_model.encode([query])[0]

    scores = sklearn_cosine(
        [query_embedding],
        local_embeddings
    )[0]

    best_index = np.argmax(scores)

    print("\nQuery:", query)
    print("Best match:", sentences[best_index])
    print("Similarity:", round(scores[best_index], 4))

# 9. USE CASE 2: DUPLICATE DETECTION

print("\n DUPLICATE DETECTION ")

duplicate_sentences = [
    "Python is a popular programming language.",
    "Python is widely used as a programming language.",
    "The weather is sunny today.",
    "It is raining heavily outside."
]

duplicate_embeddings = local_model.encode(duplicate_sentences)

duplicate_matrix = sklearn_cosine(duplicate_embeddings)

THRESHOLD = 0.75

print("Similarity threshold:", THRESHOLD)

for i in range(len(duplicate_sentences)):
    for j in range(i + 1, len(duplicate_sentences)):

        score = duplicate_matrix[i][j]

        if score >= THRESHOLD:
            print("\nPossible duplicate detected:")
            print(duplicate_sentences[i])
            print(duplicate_sentences[j])
            print("Similarity:", round(score, 4))

# 10. USE CASE 3: K-MEANS CLUSTERING

print("\n K-MEANS CLUSTERING ")

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans.fit_predict(local_embeddings)


cluster_names = {}

for cluster_id in range(3):
    members = [
        categories[i]
        for i in range(len(categories))
        if cluster_labels[i] == cluster_id
    ]

    cluster_names[cluster_id] = Counter(members).most_common(1)[0][0]

for cluster_id in range(3):
    print(f"\nCluster {cluster_id + 1}: {cluster_names[cluster_id]}")

    for i in range(len(sentences)):
        if cluster_labels[i] == cluster_id:
            print("-", sentences[i])

