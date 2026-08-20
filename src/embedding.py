import pandas as pd
from sentence_transformers import SentenceTransformer

# Load the CSV file
df = pd.read_csv("data/documents.csv")

# Load the AI embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert document text into numerical vectors
embeddings = model.encode(df["content"].tolist())

print("Number of documents:", len(df))
print("Embedding shape:", embeddings.shape)