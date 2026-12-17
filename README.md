# DocuMind — AI-Powered Document Assistant

DocuMind is an AI-powered document assistant that allows users to upload PDF documents, ask questions about their contents, and receive context-aware answers with source references.

It combines **hybrid information retrieval, query expansion, cross-encoder reranking, and large language models** to make document-based question answering more accurate and useful.

## Features

- **PDF Upload:** Upload PDF documents and automatically extract their contents.
- **Intelligent Text Chunking:** Split extracted text into manageable chunks while preserving page information.
- **Semantic Search:** Retrieve relevant passages using Sentence Transformers.
- **Hybrid Retrieval:** Combine dense vector retrieval and BM25 keyword search using Reciprocal Rank Fusion (RRF).
- **Query Expansion:** Generate alternative queries to improve retrieval coverage.
- **Cross-Encoder Reranking:** Reorder retrieved passages based on query relevance.
- **AI-Powered Answers:** Generate answers using Google's Gemini API.
- **Source References:** Display relevant chunk and page references alongside answers.
- **Conversation Persistence:** Preserve conversation history across browser refreshes using local storage.
- **Interactive Web Interface:** React-based frontend connected to a FastAPI backend.

## Architecture

```text
                  USER
                   |
                   v
             React Frontend
                   |
                   v
              FastAPI API
                   |
          +--------+--------+
          |                 |
          v                 v
      PDF Upload        User Query
          |                 |
          v                 v
     PDF Extraction     Query Expansion
          |                 |
          v                 v
     Text Chunking      Hybrid Retrieval
          |                 |
          v                 v
      Embeddings       Reciprocal Rank
          |              Fusion
          v                 |
    Document Store          v
                       Cross-Encoder
                         Reranking
                            |
                            v
                     Relevant Context
                            |
                            v
                      Gemini API
                            |
                            v
                     Generated Answer
                            |
                            v
                     Source References
```

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React, Vite, CSS |
| Backend | Python, FastAPI |
| PDF Processing | PyMuPDF |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Keyword Retrieval | BM25 |
| Hybrid Retrieval | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| Language Model | Google Gemini API |
| Conversation Storage | Browser localStorage |

## Project Structure

```text
DocuMind/
│
├── backend/
│   ├── __init__.py
│   └── main.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── ...
│   └── package.json
│
├── data/
│   └── documents/
│       └── sample.pdf
│
├── src/
│   ├── pdf_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── hybrid_retriever.py
│   ├── query_expansion.py
│   └── answer_generator.py
│
├── main.py
├── evaluation.py
├── requirements.txt
├── .env
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Apil-Maraseni/DocuMind.git
cd DocuMind
```

### 2. Set up the Python environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Replace the placeholder with your Google Gemini API key.

**Never commit your `.env` file or expose your API key publicly.**

### 4. Start the backend

From the project root:

```bash
python -m uvicorn backend.main:app --reload
```

The backend will be available at:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 5. Start the frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the frontend at:

`http://localhost:5173`

## How It Works

1. The user uploads a PDF through the React interface.
2. FastAPI receives the document and extracts its text and page information.
3. The extracted text is divided into smaller chunks.
4. Sentence Transformers generates vector embeddings for the chunks.
5. When a question is submitted, query expansion generates alternative search queries.
6. Hybrid retrieval combines semantic and keyword-based search results.
7. Reciprocal Rank Fusion merges the retrieval results.
8. A cross-encoder reranks the candidate passages.
9. The most relevant passages are passed to Gemini as context.
10. Gemini generates an answer grounded in the retrieved content, accompanied by source references.

## Current Limitations

- Only one active document is supported at a time.
- Uploaded document embeddings are stored in backend memory and are lost when the backend restarts.
- Conversation history is stored locally in the browser.
- Multiple independent conversations and persistent document storage are planned improvements.

## Future Improvements

- Multiple PDF document support.
- Persistent document and embedding storage.
- Multiple conversation management.
- PDF preview and source-page navigation.
- Improved retrieval and answer evaluation.
- Deployment for public access.

## Author

**Apil Maraseni**

Computer Engineering Student | AI/ML Enthusiast

GitHub: [Apil-Maraseni](https://github.com/Apil-Maraseni)

---

*DocuMind — Making document understanding more accessible through AI.*
