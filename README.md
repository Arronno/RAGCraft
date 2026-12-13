# RAGCraft

RAGCraft is a Python project for learning how to build a retrieval-augmented generation (RAG) pipeline. It extracts text from PDF, TXT, and Markdown files, splits it into passages, and embeds those passages locally on the CPU. ChromaDB stores the vectors and their source metadata so questions can retrieve relevant passages with filenames and PDF page numbers.

Gemini answers questions using the retrieved passages and cites its sources. FastAPI exposes the pipeline, and Streamlit provides document uploads and chat.

## Tech stack

![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/Packages-uv-DE5FE9)
![LangChain](https://img.shields.io/badge/Chunking-LangChain-1C3C3C)
![PyMuPDF](https://img.shields.io/badge/PDF-PyMuPDF-DC2626)
![Pydantic](https://img.shields.io/badge/Validation-Pydantic-E92063)
![Sentence Transformers](https://img.shields.io/badge/Embeddings-Sentence%20Transformers-FFB000)
![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector%20store-ChromaDB-625BFF)
![Rich](https://img.shields.io/badge/Logging-Rich-875DFF)
![Ruff](https://img.shields.io/badge/Linting-Ruff-D7FF64)

![Gemini Flash](https://img.shields.io/badge/Generation-Gemini%20Flash-4285F4)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

### Planned integration

![Docker](https://img.shields.io/badge/Containers-Docker-2496ED?logo=docker&logoColor=white)

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). RAGCraft uses Python 3.14, which uv can install for you.

```bash
git clone https://github.com/Arronno/RAGCraft.git
cd RAGCraft
uv python install 3.14
uv sync
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env` to enable generated answers. The first backend startup downloads the embedding model. Document indexing works without a Gemini key.

Run the backend and UI in separate terminals:

```bash
uv run uvicorn src.main:app
```

```bash
uv run streamlit run ui/streamlit_app.py
```

Open [Streamlit](http://localhost:8501) and select one or more PDF, TXT, or Markdown files in the sidebar. Click **Index documents**, then ask a question in the chat. Expand **Sources** beneath an answer to see which files and PDF pages it cites. **Clear chat** clears the conversation while keeping the indexed documents.

## Architecture

```mermaid
flowchart LR
    UI["Streamlit"] -->|Upload| API["FastAPI"]
    API --> Loader["Extract and chunk text"]
    Loader --> Embed["Sentence Transformers · CPU"]
    Embed --> DB["Persistent ChromaDB"]
    UI -->|Question| API
    API --> Query["Embed question and retrieve top-k"]
    Query --> DB
    DB --> Prompt["LangChain prompt and passage citations"]
    Prompt --> Gemini["Gemini Flash"]
    Gemini -->|Answer and citations| API
    API --> UI
```

Document text is extracted, chunked, embedded, and stored locally. When answering a question, the backend sends the question and retrieved excerpts to Gemini.

## API

Interactive Swagger documentation is available at [`/docs`](http://127.0.0.1:8000/docs).

| Endpoint | Behavior |
| --- | --- |
| `GET /health` | Reports backend status and whether Gemini is configured. |
| `POST /documents` | Accepts one or more multipart `files` fields and returns filenames and the chunk count. |
| `POST /query` | Accepts a JSON `question` and optional `top_k`. Returns answer text and source references. |

```bash
printf 'Refunds are available within 30 days.\n' > /tmp/ragcraft-policy.txt
curl --fail-with-body -F "files=@/tmp/ragcraft-policy.txt" http://127.0.0.1:8000/documents

curl --fail-with-body http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"How long do I have to request a refund?","top_k":4}'
```

An example response is:

```json
{
  "answer": "Refunds are available within 30 days [1].",
  "sources": [
    {"citation": 1, "filename": "ragcraft-policy.txt", "page_number": null}
  ]
}
```

## Configuration

Copy [.env.example](.env.example) to `.env` for local settings.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | Unset | Backend credential for Gemini generation. |
| `GEMINI_MODEL` | `gemini-3.6-flash` | Gemini model ID. |
| `CHROMA_PERSIST_DIR` | `./data/chroma` | Local index and document metadata. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | CPU model used for documents and queries. Reindex documents when changing models. |
| `CHUNK_SIZE` | `800` | Target chunk size in characters. |
| `CHUNK_OVERLAP` | `100` | Target overlap in characters. |
| `RETRIEVAL_TOP_K` | `4` | Default number of passages to retrieve. |
| `RAGCRAFT_API_URL` | `http://127.0.0.1:8000` | FastAPI URL used by Streamlit. |
| `RAGCRAFT_LOG_FILE` | `./logs/ragcraft.log` | Backend log file. Rotates at 2 MiB and keeps three backups. |

## Limitations and production deployment

- **Local, single-user design.** The API has no authentication, and all requests use the same Chroma collection. Before a multi-user deployment, add authentication, authorize uploads and queries, and isolate each user's indexed documents. Use HTTPS and per-user request limits before exposing the service.
- **One Gemini key per backend.** The current app reads one `GEMINI_API_KEY` at startup. For a hosted deployment, keep an operator-owned key in a managed secret accessible to FastAPI. The operator's Gemini project bears usage and costs. Keep the key out of browser responses, source control, and logs. [Google API key guidance](https://ai.google.dev/gemini-api/docs/api-key)
- **Bring-your-own-key is a separate feature.** To bill requests to individual users, accept keys through an authenticated HTTPS settings flow and select a Gemini client per user. Keep keys session-scoped or use encrypted server-side storage if users opt in to saving them.
- **Local persistence and session chat.** Keep `CHROMA_PERSIST_DIR` on a persistent volume if deploying on a host with ephemeral disk. Streamlit chat history is session-scoped.
- **Document and answer quality.** PDFs need extractable text. Scanned pages require OCR, which the app does not implement. Answers depend on the passages retrieved and can be incomplete. Check the cited passages for important answers.

## License

This project is available under the [MIT License](LICENSE).
