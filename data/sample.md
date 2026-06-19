# Sample Knowledge Base

## About this project
LLMOps-demo is a small Retrieval-Augmented Generation (RAG) showcase that runs
fully locally. It uses Ollama to serve a small Gemma model, LangChain for the
pipeline, FAISS as the vector store, and Streamlit for the UI.

## How RAG works here
1. Documents are split into ~800-character chunks with 100-character overlap.
2. Each chunk is embedded with the `nomic-embed-text` model via Ollama.
3. The user question is embedded the same way and the top-4 chunks are
   retrieved from FAISS by cosine similarity.
4. Retrieved chunks are stuffed into the prompt and answered by Gemma.

## Why local?
Running everything locally means no data leaves the machine, no API keys are
required, and iteration is fast once the models are pulled.
