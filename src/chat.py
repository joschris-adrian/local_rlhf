import json
import yaml
import requests
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Config
with open("configs/chat.yaml", "r") as f:
    config = yaml.safe_load(f)

OLLAMA_MODEL    = config["ollama_model"]
TOP_K           = config["top_k_chunks"]
MAX_HISTORY     = config["max_history_turns"]
OLLAMA_URL      = "http://localhost:11434/api/chat"
CHUNKS_PATH     = "data/chunks.jsonl"
INDEX_PATH      = "data/faiss.index"
EMBED_MODEL     = "sentence-transformers/paraphrase-MiniLM-L6-v2"

# Load FAISS index and chunks once at import time
embedder = SentenceTransformer(EMBED_MODEL)

index = faiss.read_index(INDEX_PATH)

chunks = []
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    for line in f:
        chunks.append(json.loads(line))


# Retrieval
def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    """Return top-k most relevant chunks for a given question."""
    query_vec = embedder.encode([question], convert_to_numpy=True).astype("float32")
    distances, indices = index.search(query_vec, top_k)
    results = []
    for idx in indices[0]:
        if 0 <= idx < len(chunks):
            results.append(chunks[idx])
    return results


# Prompt builder
def build_prompt(question: str, context_chunks: list[dict]) -> str:
    """Inject retrieved chunks as context into the user question."""
    context = "\n\n".join(
        f"[Source: {c.get('doc', 'unknown')}]\n{c['chunk']}"
        for c in context_chunks
    )
    return (
        f"Use the following document excerpts to answer the question. "
        f"If the answer is not in the excerpts, say so.\n\n"
        f"---\n{context}\n---\n\n"
        f"Question: {question}"
    )


# History management
def truncate_history(history: list[dict], max_turns: int = MAX_HISTORY) -> list[dict]:
    """Keep only the last N turns (each turn = 1 user + 1 assistant message)."""
    max_messages = max_turns * 2
    return history[-max_messages:] if len(history) > max_messages else history


# Ollama call
def call_ollama(messages: list[dict]) -> str:
    """Send conversation to Ollama and return the assistant reply."""
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
        return response.json()["message"]["content"]
    except requests.exceptions.ConnectionError:
        return "Error: Ollama is not running. Start it with `ollama serve`."
    except requests.exceptions.Timeout:
        return "Error: Ollama request timed out."
    except Exception as e:
        return f"Error: {str(e)}"


# Main chat function
def chat(
    question: str,
    history: list[dict]
) -> tuple[str, list[dict], list[dict]]:
    """
    Main entry point for the conversational assistant.

    Args:
        question: the user's current message
        history:  list of {role, content} dicts representing prior turns

    Returns:
        answer:         model reply string
        updated_history: history with new turn appended
        sources:        list of retrieved chunk dicts (for display)
    """
    # Retrieve relevant chunks for this turn
    context_chunks = retrieve(question)

    # Build context-injected user message
    user_message = build_prompt(question, context_chunks)

    # Assemble full message list for Ollama
    truncated = truncate_history(history, MAX_HISTORY)
    messages = truncated + [{"role": "user", "content": user_message}]

    # Call Ollama
    answer = call_ollama(messages)

    # Update history with the raw question (not the prompt-injected version)
    # so conversation history stays readable
    updated_history = truncated + [
        {"role": "user",      "content": question},
        {"role": "assistant", "content": answer}
    ]

    return answer, updated_history, context_chunks