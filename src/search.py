import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

# 1. Load documents
df = pd.read_csv("data/documents.csv")

# 2. Load AI embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 3. Convert documents into embeddings
embeddings = model.encode(
    df["content"].tolist(),
    convert_to_numpy=True
)

# 4. Create FAISS index
index = faiss.IndexFlatL2(embeddings.shape[1])

# 5. Add embeddings to index
index.add(embeddings)

# 6. Get query from user
query = input("Enter your search query: ")

# 7. Convert query into embedding
query_embedding = model.encode(
    [query],
    convert_to_numpy=True
)

# 8. Search top 3 results
distances, indices = index.search(query_embedding, 3)

# 9. Display results
print("\n===== SEARCH RESULTS =====\n")

for rank, (distance, index_number) in enumerate(
    zip(distances[0], indices[0]), start=1
):
    print(f"Rank: {rank}")
    print(f"Title: {df.iloc[index_number]['title']}")
    print(f"Content: {df.iloc[index_number]['content']}")
    print(f"Distance: {distance:.4f}")
    print("-" * 50)