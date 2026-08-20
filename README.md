# 🔎 Real-Time Neural Search Engine

An AI-powered semantic search engine that allows users to upload PDF documents and ask questions using natural language.

## 🚀 Features

- 📄 PDF document upload
- ✂️ PDF text extraction and chunking
- 🧠 Sentence Transformer embeddings
- 🔍 FAISS vector similarity search
- 📊 Similarity scoring
- 🤖 AI-generated answers
- 📚 Source document display
- 🌐 Streamlit web application
- ☁️ Streamlit Cloud deployment

## 🛠️ Technologies

- Python
- Streamlit
- Sentence Transformers
- FAISS
- PyPDF
- Hugging Face Transformers
- Pandas

## 🏗️ Project Architecture

```text
PDF Document
     ↓
Text Extraction
     ↓
Text Chunking
     ↓
Sentence Transformer
     ↓
Vector Embeddings
     ↓
FAISS Search
     ↓
Relevant Documents
     ↓
Local AI Model
     ↓
AI Answer

1.## 📁 Project Structure

```text
real-time-neural-search-engine/
│
├── data/
│   └── documents.csv
│
├── src/
│   ├── embedding.py
│   ├── pdf_processor.py
│   ├── search.py
│   └── vector_store.py
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md

### 2. Run Locally

Add this after the structure:

```markdown
## ▶️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/raje99999/real-time-neural-search-engine.git
cd real-time-neural-search-engine

2.Create a virtual environment
python -m venv .venv

3.Activate the environment
.venv\Scripts\Activate.ps1

4.Install dependencies
pip install -r requirements.txt

5. Add your api key
OPENAI_API_KEY=your_api_key_here

6. Run the application
streamlit run app.py
