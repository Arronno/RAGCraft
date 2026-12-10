# RAGCraft

RAGCraft is a Python project for learning how to build a retrieval-augmented generation (RAG) pipeline. It extracts text from PDF, TXT, and Markdown files, splits it into passages, and embeds those passages locally on the CPU. ChromaDB stores the vectors and their source metadata so questions can retrieve relevant passages with filenames and PDF page numbers.

The next stage will use an LLM to answer questions from the retrieved passages and cite their sources. FastAPI will expose the pipeline and Streamlit will provide document uploads and a chat interface.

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

### Planned integrations

![Gemini Flash](https://img.shields.io/badge/Generation-Gemini%20Flash-4285F4)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Containers-Docker-2496ED?logo=docker&logoColor=white)
