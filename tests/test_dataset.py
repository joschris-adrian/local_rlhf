import json
import os
import pytest

DATA_PATH = os.path.join("data", "prompts.jsonl")

def test_prompts_jsonl_exists():
    assert os.path.exists(DATA_PATH), "data/prompts.jsonl file is missing"

def test_prompts_jsonl_valid_json():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            try:
                obj = json.loads(line)
            except Exception as e:
                pytest.fail(f"Invalid JSON at line {i}: {e}")
            # check required keys
            assert "prompt" in obj, f"Line {i} missing 'prompt'"
            assert "response" in obj, f"Line {i} missing 'response'"
            assert isinstance(obj["prompt"], str), f"Line {i} prompt must be string"
            assert isinstance(obj["response"], str), f"Line {i} response must be string"
