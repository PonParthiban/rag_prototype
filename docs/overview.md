# Pinchain Overview

Pinchain is a local Retrieval-Augmented Generation (RAG) prototype.
It uses BM25 in Rust to retrieve relevant text chunks from local documents.


## Architecture

- React frontend for asking questions and viewing streamed answers.
- Go backend for validation, prompt building, and SSE streaming.
- Rust service for document ingestion and BM25 search.
