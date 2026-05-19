import pytest
from unittest.mock import patch, MagicMock
import json
import numpy as np

# Fixtures 

MOCK_CHUNKS = [
    {"chunk": "The mitochondria is the powerhouse of the cell.", "doc": "biology.txt"},
    {"chunk": "Photosynthesis occurs in the chloroplast.",        "doc": "biology.txt"},
    {"chunk": "Neural networks are inspired by the brain.",       "doc": "ml.txt"},
]

MOCK_CONFIG = {
    "ollama_model":    "mistral",
    "top_k_chunks":    3,
    "max_history_turns": 6
}

# Helpers 

def make_history(n_turns: int) -> list[dict]:
    """Generate n_turns of fake conversation history."""
    history = []
    for i in range(n_turns):
        history.append({"role": "user",      "content": f"Question {i}"})
        history.append({"role": "assistant", "content": f"Answer {i}"})
    return history


# Tests: retrieve 

@patch("chat.index")
@patch("chat.embedder")
@patch("chat.chunks", MOCK_CHUNKS)
def test_retrieve_returns_top_k(mock_embedder, mock_index):
    from chat import retrieve

    mock_embedder.encode.return_value = np.zeros((1, 384), dtype="float32")
    mock_index.search.return_value    = (
        np.array([[0.1, 0.2, 0.3]]),
        np.array([[0, 1, 2]])
    )

    results = retrieve("what is the cell?", top_k=3)
    assert len(results) == 3
    assert results[0]["doc"] == "biology.txt"


@patch("chat.index")
@patch("chat.embedder")
@patch("chat.chunks", MOCK_CHUNKS)
def test_retrieve_ignores_out_of_bounds_indices(mock_embedder, mock_index):
    from chat import retrieve

    mock_embedder.encode.return_value = np.zeros((1, 384), dtype="float32")
    mock_index.search.return_value    = (
        np.array([[0.1, 0.2]]),
        np.array([[0, 999]])   # 999 is out of bounds
    )

    results = retrieve("question", top_k=2)
    assert len(results) == 1  # only index 0 is valid


# Tests: build_prompt 

def test_build_prompt_contains_question():
    from chat import build_prompt

    prompt = build_prompt("What is photosynthesis?", MOCK_CHUNKS[:1])
    assert "What is photosynthesis?" in prompt


def test_build_prompt_contains_chunk_text():
    from chat import build_prompt

    prompt = build_prompt("Tell me about cells.", MOCK_CHUNKS[:1])
    assert "mitochondria" in prompt


def test_build_prompt_contains_source():
    from chat import build_prompt

    prompt = build_prompt("question", MOCK_CHUNKS[:1])
    assert "biology.txt" in prompt


def test_build_prompt_empty_chunks():
    from chat import build_prompt

    prompt = build_prompt("question", [])
    assert "question" in prompt  # should not crash


# Tests: truncate_history 

def test_truncate_history_within_limit():
    from chat import truncate_history

    history = make_history(3)       # 6 messages, limit is 6
    result  = truncate_history(history, max_turns=3)
    assert result == history        # nothing truncated


def test_truncate_history_exceeds_limit():
    from chat import truncate_history

    history = make_history(10)      # 20 messages
    result  = truncate_history(history, max_turns=3)
    assert len(result) == 6         # 3 turns = 6 messages


def test_truncate_history_keeps_most_recent():
    from chat import truncate_history

    history = make_history(5)
    result  = truncate_history(history, max_turns=2)
    assert result[-1]["content"] == "Answer 4"   # last assistant message kept
    assert result[0]["content"]  == "Question 3" # older messages dropped


def test_truncate_history_empty():
    from chat import truncate_history

    result = truncate_history([], max_turns=6)
    assert result == []


# Tests: call_ollama 

@patch("chat.requests.post")
def test_call_ollama_returns_content(mock_post):
    from chat import call_ollama

    mock_post.return_value.status_code = 200
    mock_post.return_value.json.return_value = {
        "message": {"content": "This is the answer."}
    }

    result = call_ollama([{"role": "user", "content": "hello"}])
    assert result == "This is the answer."


@patch("chat.requests.post", side_effect=Exception("connection refused"))
def test_call_ollama_handles_error(mock_post):
    from chat import call_ollama

    result = call_ollama([{"role": "user", "content": "hello"}])
    assert "Error" in result


@patch("chat.requests.post")
def test_call_ollama_sends_correct_model(mock_post):
    from chat import call_ollama

    mock_post.return_value.status_code = 200
    mock_post.return_value.json.return_value = {
        "message": {"content": "ok"}
    }

    call_ollama([{"role": "user", "content": "hi"}])
    payload = mock_post.call_args[1]["json"]
    assert payload["model"] == MOCK_CONFIG["ollama_model"]


# Tests: chat (integration) 

@patch("chat.call_ollama", return_value="The answer is 42.")
@patch("chat.retrieve",    return_value=MOCK_CHUNKS[:2])
def test_chat_returns_answer(mock_retrieve, mock_ollama):
    from chat import chat

    answer, history, sources = chat("What is the answer?", [])
    assert answer == "The answer is 42."


@patch("chat.call_ollama", return_value="The answer is 42.")
@patch("chat.retrieve",    return_value=MOCK_CHUNKS[:2])
def test_chat_appends_to_history(mock_retrieve, mock_ollama):
    from chat import chat

    _, history, _ = chat("What is the answer?", [])
    assert history[-2]["role"]    == "user"
    assert history[-1]["role"]    == "assistant"
    assert history[-1]["content"] == "The answer is 42."


@patch("chat.call_ollama", return_value="reply")
@patch("chat.retrieve",    return_value=MOCK_CHUNKS[:1])
def test_chat_history_stores_raw_question_not_prompt(mock_retrieve, mock_ollama):
    from chat import chat

    question = "What is photosynthesis?"
    _, history, _ = chat(question, [])
    user_message = history[-2]["content"]
    assert user_message == question             # raw question, not the injected prompt
    assert "Source:" not in user_message


@patch("chat.call_ollama", return_value="reply")
@patch("chat.retrieve",    return_value=MOCK_CHUNKS[:1])
def test_chat_returns_sources(mock_retrieve, mock_ollama):
    from chat import chat

    _, _, sources = chat("question", [])
    assert len(sources) == 1
    assert "chunk" in sources[0]


@patch("chat.call_ollama", return_value="reply")
@patch("chat.retrieve",    return_value=MOCK_CHUNKS[:1])
def test_chat_preserves_existing_history(mock_retrieve, mock_ollama):
    from chat import chat

    prior_history = make_history(2)
    _, updated, _ = chat("new question", prior_history)
    assert len(updated) >= len(prior_history)