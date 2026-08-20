import os
from dotenv import load_dotenv
from openai import OpenAI

from transformers import pipeline

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="Real-Time Neural Search Engine",
    page_icon="🔎",
    layout="wide"
)

@st.cache_resource
def load_local_model():
    return pipeline(
        "text-generation",
        model="distilgpt2"
    )

local_model = load_local_model()

from src.vector_store import create_index, search_index
from src.pdf_processor import extract_text_from_pdf, split_text


# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="Neural Search Engine",
    page_icon="🔎"
)

st.title("🔎 Real-Time Neural Search Engine")

st.write(
    "Search documents using AI semantic understanding."
)


# -----------------------------
# Load documents
# -----------------------------

@st.cache_data
def load_documents():

    return pd.read_csv(
        "data/documents.csv"
    )


# -----------------------------
# Load AI model
# -----------------------------

@st.cache_resource
def load_model():

    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )


df = load_documents()

model = load_model()


# -----------------------------
# Create document embeddings
# -----------------------------

embeddings = model.encode(
    df["content"].tolist(),
    convert_to_numpy=True
)


# -----------------------------
# Create FAISS index
# -----------------------------

index = create_index(
    embeddings
)


# -----------------------------
# PDF Upload
# -----------------------------

st.sidebar.header(
    "📄 Upload PDF"
)

uploaded_pdf = st.sidebar.file_uploader(
    "Upload a PDF document",
    type=["pdf"]
)


if uploaded_pdf is not None:

    pdf_text = extract_text_from_pdf(
        uploaded_pdf
    )

    if pdf_text.strip():

        chunks = split_text(
            pdf_text
        )

        st.sidebar.success(
            f"PDF processed: {len(chunks)} chunks"
        )

        # Create embeddings for chunks

        chunk_embeddings = model.encode(
            chunks,
            convert_to_numpy=True
        )

        # Add chunks to FAISS

        index.add(
            chunk_embeddings
        )

        # Add chunks to dataframe

        new_rows = pd.DataFrame({

            "id": range(
                len(df) + 1,
                len(df) + len(chunks) + 1
            ),

            "title": [
                uploaded_pdf.name
            ] * len(chunks),

            "content": chunks

        })

        df = pd.concat(
            [
                df,
                new_rows
            ],
            ignore_index=True
        )

        st.sidebar.success(
            "PDF chunks added to search!"
        )

    else:

        st.sidebar.error(
            "Could not extract text from this PDF."
        )


# -----------------------------
# Search box
# -----------------------------

query = st.text_input(

    "Enter your search query:",

    placeholder=(
        "Example: What is machine learning?"
    )
)


# -----------------------------
# Search button
# -----------------------------

# Search button
if st.button("🔍 Search"):

    if query.strip():

        # Convert query into embedding
        query_embedding = model.encode(
            [query],
            convert_to_numpy=True
        )

        # Number of results
        top_k = min(
            10,
            len(df)
        )

        # Search FAISS
        distances, indices = search_index(
            index,
            query_embedding,
            top_k=top_k
        )

        # Prepare context from search results
        context = ""

        for distance, idx in zip(
            distances[0],
            indices[0]
        ):
            context += df.iloc[idx]["content"][:1500] + "\n\n"

        st.subheader("🔎 Top Results")

        prompt = f"""
You are an AI assistant for a document search engine.

Answer the user's question using ONLY the information provided in the context.

Rules:
- Give a clear and simple answer.
- Do not invent information.
- If the answer is not available in the context, say:
  "I could not find the answer in the uploaded documents."
- Keep the answer concise.

Context:
{context}

Question:
{query}

Answer:
"""

        result = local_model(
    prompt,
    max_new_tokens=80,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    repetition_penalty=1.5,
    no_repeat_ngram_size=3
)

        st.subheader("🤖 AI Answer")
        st.write(result[0]["generated_text"])

        st.subheader("📚 Sources")

        source_documents = set()

        for distance, idx in zip(
            distances[0],
            indices[0]
        ):
            source_documents.add(
                df.iloc[idx]["title"]
            )

        for source in source_documents:
            st.write(f"📄 {source}")

        # Keep only the best result for each document title.
        shown_documents = set()
        rank = 1

        for distance, idx in zip(
            distances[0],
            indices[0]
        ):

            title = df.iloc[idx]["title"]

            # Skip duplicate documents
            if title in shown_documents:
                continue

            shown_documents.add(title)

            st.write(
                f"### {rank}. {title}"
            )

            st.write(
                df.iloc[idx]["content"][:1000]
            )

            # Similarity score
            similarity = 1 / (1 + distance)

            similarity_percent = similarity * 100

            st.caption(
                f"Similarity Score: "
                f"{similarity_percent:.2f}%"
            )

            st.divider()

            rank += 1

            if rank > 3:
                break

    else:

        st.warning(
            "Please enter a search query."
        )