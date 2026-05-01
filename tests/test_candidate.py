def test_candidate_generation_format(tmp_path):
    import json
    sample = {"prompt": "Hello", "candidates": ["Hi", "Hey"]}
    path = tmp_path / "candidates.jsonl"
    with open(path, "w") as f:
        f.write(json.dumps(sample) + "\n")
    with open(path) as f:
        obj = json.loads(f.readline())
    assert "prompt" in obj and "candidates" in obj
