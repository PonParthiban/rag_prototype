# Pinchain Pipeline Specification

## Go Backend Coordinator

The Go backend acts as the HTTP API gateway. It validates incoming user questions, enforces character limits, queries the Rust retrieval service over HTTP JSON, and builds a compact prompt for the LLM.

## Llama.cpp Inference

Pinchain uses a Qwen model in the 3.5B to 4B parameter range served by llama.cpp in GGUF Q4 quantization. Keeping top-K between 3 and 5 chunks ensures the prompt fits comfortably inside the model context window.

## SSE Streaming

Responses are streamed token by token from llama.cpp through the Go backend to the React frontend using Server-Sent Events (SSE). If the client disconnects, Go cancels the upstream request context.

## Grounding and Citations

Retrieved chunks are labeled [1], [2], and [3] in the prompt. The model must cite these bracketed labels and reply that the documents do not contain the answer when context is insufficient.
